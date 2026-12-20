"""Steady SWRO equations in SI units. Field order is (u, v, w, p, c)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor

Field = Callable[[Tensor], Tensor]


@dataclass(frozen=True)
class Physics:
    rho: float
    mu: float
    diffusivity: float
    length: float
    q_scale: Sequence[float]

    def __post_init__(self):
        scales = tuple(float(s) for s in self.q_scale)
        values = np.asarray((self.rho, self.mu, self.diffusivity, self.length, *scales))
        if len(scales) != 5 or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Expected positive physical constants and five positive field scales")
        object.__setattr__(self, "q_scale", scales)

    @property
    def residual_scale(self) -> tuple[float, ...]:
        u, p, c = max(self.q_scale[:3]), self.q_scale[3], self.q_scale[4]
        length = self.length
        momentum = max(self.rho * u**2, self.mu * u / length, p) / length
        transport = max(u, self.diffusivity / length) * c / length
        return u / length, momentum, momentum, momentum, transport


def data_loss(pred: Tensor, target: Tensor, phys: Physics) -> Tensor:
    error = (pred - target) / pred.new_tensor(phys.q_scale)
    return error.square().sum(dim=-1).mean()


def relative_error(pred: Tensor, target: Tensor, phys: Physics) -> Tensor:
    scale = pred.new_tensor(phys.q_scale)
    norm = torch.linalg.vector_norm(target / scale)
    return torch.linalg.vector_norm((pred - target) / scale) / norm.clamp_min(torch.finfo(pred.dtype).tiny)


def _grad(y: Tensor, x: Tensor, *, create_graph=True, retain_graph=True) -> Tensor:
    # Each output row depends only on its own coordinate.
    if not y.requires_grad:
        return torch.zeros_like(x)
    g = torch.autograd.grad(
        y.sum(), x, create_graph=create_graph, retain_graph=retain_graph, allow_unused=True
    )[0]
    return g if g is not None else torch.zeros_like(x)


def _laplacian(grad: Tensor, xyz: Tensor) -> Tensor:
    return sum(_grad(grad[:, k], xyz)[:, k] for k in range(3))


@torch.enable_grad()
def pde_residual(field: Field, xyz: Tensor, phys: Physics) -> Tensor:
    """Normalized continuity, three momentum equations and solute transport."""
    x = xyz.detach().requires_grad_(True)
    q = field(x)
    grads = [_grad(q[:, i], x) for i in range(5)]
    divergence = sum(grads[i][:, i] for i in range(3))
    velocity = q[:, :3]
    momentum = [
        phys.rho * (velocity * grads[i]).sum(1) + grads[3][:, i]
        - phys.mu * _laplacian(grads[i], x)
        for i in range(3)
    ]
    solute = (velocity.detach() * grads[4]).sum(1) - phys.diffusivity * _laplacian(grads[4], x)
    residual = torch.stack([divergence, *momentum, solute], dim=1)
    return residual / residual.new_tensor(phys.residual_scale)


@torch.enable_grad()
def sampling_indicators(
    fields: Sequence[Field], alpha: Tensor, xyz: Tensor, phys: Physics
) -> tuple[Tensor, Tensor]:
    """Return local variation and operator disagreement before pool normalization."""
    x = xyz.detach().requires_grad_(True)
    weights = torch.as_tensor(alpha, dtype=x.dtype, device=x.device).detach().reshape(-1, 1, 1)
    if len(weights) != len(fields) or not fields:
        raise ValueError("Each inherited operator needs one mixture weight")
    predictions = torch.stack([f(x) for f in fields]) / x.new_tensor(phys.q_scale)
    prior = (predictions * weights).sum(0)
    variation_sq = sum(
        _grad(prior[:, k], x, create_graph=False, retain_graph=k < 4).square().sum(1)
        for k in range(5)
    )
    disagreement = (weights * (predictions.detach() - prior.detach()).square()).sum((0, 2))
    return phys.length * variation_sq.sqrt(), disagreement


@dataclass
class BoundaryBatch:
    points: dict[str, Tensor]
    u0: float
    c_in: float
    c_m: float


@dataclass
class Boundary:
    interior: np.ndarray
    points: dict[str, np.ndarray]
    u0: float
    c_in: float
    c_m: float

    def sample(self, n: int, rng: np.random.Generator, device, dtype=torch.float32) -> BoundaryBatch:
        if n < 1:
            raise ValueError("Boundary batch size must be positive")
        batch = {}
        # Paired coordinates, normals and target values share indices.
        for group in (
            ("inlet", "inlet_velocity"), ("membrane",), ("spacer", "spacer_normal"),
            ("left", "right"), ("outlet", "outlet_pressure"),
        ):
            points = self.points.get(group[0])
            if points is None or len(points) == 0:
                continue
            indices = rng.choice(len(points), size=n, replace=False) if n < len(points) else slice(None)
            for key in group:
                if key in self.points:
                    batch[key] = torch.as_tensor(self.points[key][indices], dtype=dtype, device=device)
        if not batch:
            raise ValueError("No boundary points found. Supply boundary data or use a larger point cloud.")
        return BoundaryBatch(batch, self.u0, self.c_in, self.c_m)


def _load_geometry(path: Path, u0: float, c_in: float, c_m: float) -> Boundary:
    keys = ("interior", "inlet", "inlet_velocity", "membrane", "spacer", "spacer_normal", "left", "right")
    with np.load(path, allow_pickle=False) as src:
        missing = set(keys).difference(src.files)
        if missing:
            raise ValueError(f"{path}: missing arrays {sorted(missing)}")
        if "outlet" in src or "outlet_pressure" in src:
            if not {"outlet", "outlet_pressure"} <= set(src.files):
                raise ValueError(f"{path}: provide both outlet and outlet_pressure")
            keys += ("outlet",)
        points = {k: np.asarray(src[k], dtype=np.float32) for k in keys}
        for key, x in points.items():
            if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
                raise ValueError(f"{path}: {key} must be a non-empty finite (N, 3) array")
        for a, b in (("inlet", "inlet_velocity"), ("spacer", "spacer_normal"), ("left", "right")):
            if len(points[a]) != len(points[b]):
                raise ValueError(f"{path}: inconsistent lengths of {a} and {b}")
        if "outlet" in points:
            pressure = np.asarray(src["outlet_pressure"], dtype=np.float32).reshape(-1)
            if len(pressure) != len(points["outlet"]) or not np.isfinite(pressure).all():
                raise ValueError(f"{path}: invalid outlet_pressure")
            points["outlet_pressure"] = pressure
        c_in = float(np.asarray(src.get("c_in", c_in)).item())
        c_m = float(np.asarray(src.get("c_m", c_m)).item())
        weights = np.asarray(src.get("inlet_weight", np.ones(len(points["inlet"])))).reshape(-1)
    if not np.isfinite([c_in, c_m, u0]).all() or u0 <= 0:
        raise ValueError(f"{path}: concentrations must be finite and U0 positive")
    if (len(weights) != len(points["inlet"]) or not np.isfinite(weights).all()
            or (weights < 0).any() or weights.sum() <= 0):
        raise ValueError(f"{path}: invalid inlet_weight")
    mean_speed = np.average(points["inlet_velocity"][:, 0], weights=weights)
    if mean_speed <= 0:
        raise ValueError(f"{path}: inlet profile must have a positive streamwise mean")
    points["inlet_velocity"] *= u0 / mean_speed
    norm = np.linalg.norm(points["spacer_normal"], axis=1, keepdims=True)
    if (norm == 0).any():
        raise ValueError(f"{path}: zero spacer normal")
    points["spacer_normal"] /= norm
    return Boundary(points.pop("interior"), points, u0, c_in, c_m)


def _surface_normals(wall: np.ndarray, pool: np.ndarray, thickness: float) -> np.ndarray:
    normals = np.zeros_like(wall)
    if not len(wall) or len(pool) < 49:
        return normals
    # Estimate the normal from directions into the fluid half-space.
    distance, idx = cKDTree(pool).query(wall, k=49)
    offset = pool[idx[:, 1:]] - wall[:, None, :]
    directions = offset / distance[:, 1:, None].clip(min=1e-15)
    mean = directions.mean(axis=1, keepdims=True)
    centered = directions - mean
    values, vectors = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
    normal = vectors[:, :, 0]
    valid = ((distance[:, -1] < 0.25 * thickness) & (values[:, 0] < 0.65 * values[:, 1])
             & (np.abs((mean[:, 0] * normal).sum(axis=1)) > 0.1))
    # Unresolved normals contribute no flux term.
    normals[valid] = normal[valid]
    return normals


def prepare_boundary(task, path: str | Path | None = None, *, c_in=611.0, c_m=672.1) -> Boundary:
    """Read mesh data or estimate boundary sets from pool geometry and descriptor values."""
    u0 = float(task.cond[-1])
    if path is not None:
        return _load_geometry(Path(path), u0, c_in, c_m)

    pool = task.x[task.pool]
    lo, hi = np.asarray(task.lo), np.asarray(task.hi)
    tol = (hi - lo) * 1e-6
    near_lo, near_hi = pool <= lo + tol, pool >= hi - tol
    membrane = near_lo[:, 2] | near_hi[:, 2]
    left = pool[near_lo[:, 1] & ~membrane]
    right = left.copy()
    right[:, 1] = hi[1]
    points = {
        "inlet": pool[near_lo[:, 0] & ~membrane],
        "membrane": pool[membrane],
        "left": left,
        "right": right,
    }

    # Only descriptor observations are available before adaptation.
    desc = task.x[task.desc]
    inside = ((desc > lo + tol) & (desc < hi - tol)).all(axis=1)
    stagnant = (task.q[task.desc, :3] == 0).all(axis=1)
    spacer_ids = task.desc[inside & stagnant]
    spacer = task.x[spacer_ids]
    points["spacer"] = spacer
    points["spacer_normal"] = _surface_normals(spacer, pool, hi[2] - lo[2])
    interior = pool[~(near_lo | near_hi).any(axis=1) & ~np.isin(task.pool, spacer_ids)]
    if not len(interior):
        raise ValueError("No interior collocation points found")
    return Boundary(interior, points, u0, c_in, c_m)


@torch.enable_grad()
def boundary_loss(field: Field, bc: BoundaryBatch, phys: Physics) -> Tensor:
    """Average normalized squared boundary residual over sampled points."""
    p = bc.points
    scale = next(iter(p.values())).new_tensor(phys.q_scale)
    errors = []
    if "inlet" in p:
        q = field(p["inlet"])
        if "inlet_velocity" in p:
            velocity = ((q[:, :3] - p["inlet_velocity"]) / scale[:3]).square().sum(1)
        else:
            velocity = ((q[:, 0].mean() - bc.u0) / scale[0]).square()
        errors.append(velocity + ((q[:, 4] - bc.c_in) / scale[4]).square())
    if "membrane" in p:
        q = field(p["membrane"])
        errors.append((q[:, :3] / scale[:3]).square().sum(1) + ((q[:, 4] - bc.c_m) / scale[4]).square())
    if "spacer" in p:
        x = p["spacer"].detach().requires_grad_(True)
        q = field(x)
        flux = (_grad(q[:, 4], x) * p["spacer_normal"]).sum(1)
        errors.append((q[:, :3] / scale[:3]).square().sum(1) + (flux * phys.length / scale[4]).square())
    if "left" in p:
        errors.append(((field(p["left"]) - field(p["right"])) / scale).square().sum(1))
    if "outlet" in p:
        errors.append(((field(p["outlet"])[:, 3] - p["outlet_pressure"]) / scale[3]).square())
    return torch.cat(errors).mean()
