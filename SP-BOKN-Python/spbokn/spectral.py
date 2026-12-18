"""Sparse reconstruction, spectral signatures and task ordering."""

import numpy as np
from scipy.spatial import cKDTree

EPS = 1e-12


def descriptor(task, shape, modes, scales, mask_radius=1.5):
    # Reference coordinates in the unit box, shared by all tasks.
    shape = np.asarray(shape, dtype=int)
    modes = np.asarray(modes, dtype=int)
    if np.any(shape <= 2 * modes) or np.any(modes < 0):
        raise ValueError("Low-frequency support exceeds the grid")
    extent = task.hi - task.lo
    grid = np.indices(tuple(shape)).reshape(3, -1).T / (shape - 1)
    points = (task.x[task.desc] - task.lo) / extent
    tree = cKDTree(points)
    dist, idx = tree.query(grid, k=min(6, len(points)))
    weights = 1 / np.maximum(dist, EPS) ** 2
    weights /= weights.sum(1, keepdims=True)
    values = task.q[task.desc, :4] / np.asarray(scales[:4])
    field = np.einsum("ni,nic->nc", weights, values[idx])
    # Node support excludes voids without reading any additional field values.
    mesh = (task.x - task.lo) / extent * (shape - 1)
    near = cKDTree(mesh).query(grid * (shape - 1), distance_upper_bound=mask_radius)[0]
    field[~np.isfinite(near)] = 0
    return signature(field.reshape(*shape, 4), modes)


def signature(field, modes):
    axes = [np.arange(-n, n + 1) for n in modes]
    spec = np.fft.fftn(field, axes=(0, 1, 2))
    amp = np.abs(spec[np.ix_(*axes)]).reshape(-1, 4)
    fft = (amp / (amp.sum(0) + EPS)).T.ravel()
    # Radial bins in units of the reference fundamental frequency.
    freq = [a * (n - 1) / n for a, n in zip(axes, field.shape)]
    radius = np.linalg.norm(np.stack(np.meshgrid(*freq, indexing="ij")), axis=0)
    bins = np.floor(radius.ravel() + 0.5).astype(int)
    psd = np.stack([(amp[bins == j] ** 2).mean(0) for j in np.unique(bins)]).T.ravel()
    energy = np.linalg.svd(field.reshape(-1, 4), compute_uv=False) ** 2
    pod = energy / (energy.sum() + EPS)
    if not np.isfinite(energy.sum()) or energy.sum() == 0:
        raise ValueError("Invalid reconstructed field")
    return np.concatenate([b / (np.linalg.norm(b) + EPS) for b in (fft, psd, pod)])


def distances(z):
    norms = np.linalg.norm(z, axis=1)
    d = np.clip(1 - z @ z.T / (norms[:, None] * norms + EPS), 0, 2)
    np.fill_diagonal(d, 0)
    return d


def nearest_order(d, first=0):
    left = np.ones(len(d), dtype=bool)
    order = [first]
    left[first] = False
    while left.any():
        remaining = np.flatnonzero(left)
        nxt = int(remaining[d[order[-1], remaining].argmin()])
        order.append(nxt)
        left[nxt] = False
    return order


def medoids(d, members, k):
    ids = np.asarray(members, dtype=int)
    if not 1 <= k <= len(ids):
        raise ValueError("Invalid cluster count")
    sub = d[np.ix_(ids, ids)]
    centers = [int(sub.sum(1).argmin())]
    for _ in range(k - 1):
        nearest = sub[:, centers].min(1)
        nearest[centers] = -1
        centers.append(int(nearest.argmax()))
    for _ in range(100):
        label = sub[:, centers].argmin(1)
        label[centers] = np.arange(k)
        groups = [np.flatnonzero(label == j) for j in range(k)]
        updated = [int(g[sub[np.ix_(g, g)].sum(1).argmin()]) for g in groups]
        if updated == centers:
            return [(int(ids[m]), ids[g].tolist()) for m, g in zip(centers, groups)]
        centers = updated
    raise RuntimeError("K-medoids did not converge")
