"""SWRO 任务索引、COMSOL 数据读取及观测划分。"""

from __future__ import annotations

import csv
import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd


CONDITION_COLUMNS = ("L_tot", "D1_A", "D2_A", "D1_B", "D2_B", "D_tot", "alpha", "U0")
SPLIT_FRACTIONS = (0.60, 0.10, 0.05, 0.05, 0.05, 0.15)
_NAME = re.compile(r"Results_(\d+)\.csv", re.IGNORECASE)
_FIELDS = ("x", "y", "z", "u3 (m/s)", "v3 (m/s)", "w3 (m/s)", "p3 (Pa)", "c2 (mol/m^3)")


@dataclass(frozen=True)
class Record:
    task_id: int
    path: Path
    nodes: int | None = None


@dataclass
class Task:
    task_id: int
    x: np.ndarray
    q: np.ndarray
    cond: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    pool: np.ndarray
    cons: np.ndarray
    val_task: np.ndarray
    val_op: np.ndarray
    val_new: np.ndarray
    test: np.ndarray
    desc: np.ndarray
    row_ids: np.ndarray
    is_proxy: bool


def _header(path: Path) -> int:
    nodes = None
    with path.open("rb") as stream:
        for _ in range(64):
            line = stream.readline().decode("utf-8-sig", errors="replace").strip()
            if not line.startswith("%"):
                break
            key, _, value = line[1:].strip().partition(",")
            if key == "Model":
                model = re.fullmatch(r"SWRO_par(\d+)_end\.mph", value.strip())
                name = _NAME.fullmatch(path.name)
                if model and name and int(model[1]) != int(name[1]):
                    raise ValueError(f"{path}: COMSOL model ID differs from filename")
            if key == "Nodes":
                nodes = int(value)
            if key == "Length unit" and value.strip() != "m":
                raise ValueError(f"{path}: coordinates must be in metres")
            if key == "x" and nodes and nodes > 0:
                fields = tuple(item.strip() for item in line[1:].split(","))
                if fields[:8] == _FIELDS:
                    return nodes
    raise ValueError(f"{path}: expected COMSOL nodes and x,y,z,u3,v3,w3,p3,c2 in SI units")


def build_manifest(
    root: str | Path, *, order: str | Path | Iterable[int] | None = None,
    expected: int | None = 970,
) -> list[Record]:
    """按原始任务编号或指定的 task_id 顺序读取清单。"""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    records = {}
    for path in root.rglob("Results_*.csv"):
        match = _NAME.fullmatch(path.name)
        if not match:
            continue
        task_id = int(match[1])
        if task_id in records:
            raise ValueError(f"duplicate task {task_id}: {records[task_id].path}, {path}")
        records[task_id] = Record(task_id, path, _header(path))
    if not records or (expected is not None and len(records) != expected):
        raise ValueError(f"{root}: found {len(records)} raw tasks, expected {expected or 'at least one'}")
    if isinstance(order, (str, Path)):
        with Path(order).open(encoding="utf-8-sig", newline="") as stream:
            order = [int(row["task_id"]) for row in csv.DictReader(stream)]
    ids = sorted(records) if order is None else [int(i) for i in order]
    if len(ids) != len(records) or set(ids) != set(records):
        raise ValueError("task order must contain each raw task_id exactly once")
    return [records[i] for i in ids]


def read_conditions(path: str | Path) -> dict[int, np.ndarray]:
    """按原始编号关联工况，不使用行号。"""
    result = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"task_id", *CONDITION_COLUMNS}
        missing = required.difference(rows.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in rows:
            try:
                task_id = int(row["task_id"])
                values = np.array([float(row[k]) for k in CONDITION_COLUMNS])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{rows.line_num}: incomplete or invalid conditions") from exc
            if task_id in result:
                raise ValueError(f"{path}: duplicate task_id {task_id}")
            if not np.isfinite(values).all() or np.any(values[:6] <= 0) or values[-1] <= 0:
                raise ValueError(f"{path}: invalid physical parameters for task {task_id}")
            result[task_id] = values
    return result


def _read_csv(record: Record) -> np.ndarray:
    nodes = record.nodes or _header(record.path)
    values = np.empty((nodes, 8), dtype=np.float64)
    offset = 0
    with pd.read_csv(
        record.path, comment="%", header=None, usecols=range(8), dtype=np.float64,
        float_precision="round_trip", chunksize=131072, encoding_errors="replace",
    ) as chunks:
        for chunk in chunks:
            end = offset + len(chunk)
            a = chunk.to_numpy(copy=False)
            if end > nodes or not np.isfinite(a).all():
                raise ValueError(f"{record.path}: extra nodes or non-finite values near row {offset}")
            values[offset:end] = a
            offset = end
    if offset != nodes:
        raise ValueError(f"{record.path}: expected {nodes} nodes, got {offset}")
    return values


def _load_values(record: Record, cache_dir: str | Path | None) -> np.ndarray:
    if cache_dir is None:
        return _read_csv(record)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    stat = record.path.stat()
    key = f"swro-v1:{record.path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    dest = cache / f"{record.task_id}-{digest}.npy"
    if not dest.is_file():
        values = _read_csv(record)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            with tmp.open("wb") as stream:
                np.save(stream, values, allow_pickle=False)
            if not dest.exists():
                os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    values = np.load(dest, mmap_mode="c", allow_pickle=False)
    if (values.dtype != np.float64 or values.ndim != 2 or values.shape[1] != 8
            or (record.nodes and len(values) != record.nodes)):
        raise ValueError(f"{dest}: invalid cached field array")
    return values


def _descriptor_indices(x, lo, hi, pool, count, rng):
    # 保留原网格密度，增加膜面和进出口附近的采样权重。
    if not 1 <= count <= len(pool):
        raise ValueError(f"desc_count must be in [1, {len(pool)}]")
    scaled = (x[pool] - lo) / (hi - lo)
    distance = np.minimum(scaled, 1.0 - scaled)
    weights = 1.0 + 3.0 * np.exp(-distance[:, 2] / 0.04) + 2.0 * np.exp(-distance[:, 0] / 0.05)
    return rng.choice(pool, size=count, replace=False, p=weights / weights.sum())


def _proxy(x, q, lo, hi, desc):
    # 代理仅使用几何坐标和已计入预算的速度观测。
    extent = hi - lo
    scaled = (x[desc] - lo) / extent
    velocity = q[desc, :3]
    k = max(1, int(np.ceil(len(desc) * 0.02)))
    inlet = np.argpartition(scaled[:, 0], k - 1)[:k]
    u0 = max(velocity[inlet, 0].mean(), np.finfo(float).eps)
    rms = np.sqrt(np.mean(velocity**2, axis=0))
    return np.r_[extent, scaled[:, 2].std(), rms, u0]


def load_task(
    record: Record, cache_dir: str | Path | None = None, *, seed: int = 42,
    max_points: int = 0, desc_count: int = 4096, fractions=SPLIT_FRACTIONS,
    conditions: Mapping[int, np.ndarray] | None = None,
) -> Task:
    """以 SI 单位返回场量，所有分区均索引同一任务内的 x、q。"""
    fractions = np.asarray(fractions, dtype=float)
    if fractions.shape != (6,) or np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1):
        raise ValueError("expected six positive split fractions summing to one")
    if max_points < 0:
        raise ValueError("max_points must be zero or positive")
    if conditions is not None and record.task_id not in conditions:
        raise KeyError(f"missing conditions for task {record.task_id}")
    values = _load_values(record, cache_dir)
    lo, hi = values[:, :3].min(0), values[:, :3].max(0)
    if np.any(hi <= lo):
        raise ValueError(f"{record.path}: zero domain extent")
    seeds = np.random.SeedSequence([seed, record.task_id]).spawn(3)
    sample_rng, split_rng, desc_rng = map(np.random.default_rng, seeds)
    if 0 < max_points < len(values):
        rows = np.sort(sample_rng.choice(len(values), max_points, replace=False))
        values = values[rows]
    else:
        rows = np.arange(len(values))
    x, q = values[:, :3], values[:, 3:8]
    cuts = np.rint(len(x) * fractions.cumsum()[:-1]).astype(int)
    parts = np.split(split_rng.permutation(len(x)), cuts)
    if any(len(part) == 0 for part in parts):
        raise ValueError("too few observations for the requested six disjoint subsets")
    desc = _descriptor_indices(x, lo, hi, parts[0], desc_count, desc_rng)
    if conditions is None:
        cond = _proxy(x, q, lo, hi, desc)
    else:
        cond = np.asarray(conditions[record.task_id], dtype=np.float64)
        if cond.shape != (8,) or not np.isfinite(cond).all():
            raise ValueError(f"expected eight finite conditions for task {record.task_id}")
    return Task(record.task_id, x, q, cond, lo, hi, *parts, desc, rows, conditions is None)
