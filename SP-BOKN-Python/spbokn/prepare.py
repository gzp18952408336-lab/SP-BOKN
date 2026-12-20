import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .data import CONDITION_COLUMNS, build_manifest, load_task, read_conditions
from .spectral import descriptor, distances, medoids, nearest_order


def load_record(record, cache, cfg, conditions):
    return load_task(record, cache, seed=cfg.seed, max_points=cfg.max_points,
                     desc_count=cfg.desc_count, fractions=tuple(cfg.fractions),
                     conditions=conditions)


def extract(job):
    record, cache, cfg, dest = job
    if dest.exists():
        return record.task_id
    task = load_record(record, cache, cfg, None)
    z = descriptor(task, cfg.grid, cfg.modes, cfg.q_scale, cfg.mask_radius)
    tmp = dest.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, z=z, proxy=task.cond, size=len(task.x), pool=len(task.pool),
             n_desc=len(task.desc))
    os.replace(tmp, dest)
    return record.task_id


def manifest(data, cfg):
    records = build_manifest(data, expected=cfg.expected)
    return records[:cfg.limit] if cfg.limit else records


def descriptor_metadata(records, cfg):
    settings = {k: getattr(cfg, k) for k in (
        "seed", "max_points", "desc_count", "fractions", "grid", "modes", "q_scale", "mask_radius")}
    settings["sources"] = [(r.task_id, r.path.stat().st_size, r.path.stat().st_mtime_ns) for r in records]
    return json.dumps(settings, sort_keys=True)


def check_descriptors(run, records, cfg):
    saved = (run / "descriptors" / "inputs.json").read_text(encoding="utf-8")
    if saved != descriptor_metadata(records, cfg):
        raise ValueError("Descriptor settings, split or source changed. Prepare a new directory.")


def prepare(data, run, cfg, workers=1, cache=True, shard=0, shards=1):
    if workers < 1 or not 0 <= shard < shards:
        raise ValueError("Invalid worker or shard count")
    records = manifest(data, cfg)
    dest = run / "descriptors"
    dest.mkdir(parents=True, exist_ok=True)
    meta = descriptor_metadata(records, cfg)
    info = dest / "inputs.json"
    if info.exists() and info.read_text(encoding="utf-8") != meta:
        raise ValueError("Input or descriptor configuration changed. Choose a new run directory.")
    tmp = dest / f"inputs-{os.getpid()}-{shard}.tmp"
    tmp.write_text(meta, encoding="utf-8")
    os.replace(tmp, info)
    jobs = [(r, run / "mesh" if cache else None, cfg, dest / f"{r.task_id}.npz")
            for r in records[shard::shards]]
    with ProcessPoolExecutor(workers) as pool:
        results = pool.map(extract, jobs) if workers > 1 else map(extract, jobs)
        for n, task_id in enumerate(results, 1):
            if n % 10 == 0 or n == len(jobs):
                print(f"Descriptors {n}/{len(jobs)}  task={task_id}", flush=True)


def complete_conditions(raw, proxies, initial):
    result = raw.copy()
    known = np.isfinite(raw).all(1)
    reference = np.array([i for i in initial if known[i]], dtype=int)
    if not len(reference):
        raise ValueError("No known operating conditions in the initial collection")
    sigma = proxies[reference].std(0).clip(min=1e-12)
    for i in np.flatnonzero(~known):
        x, y, z = proxies[i, :3]
        # The SWRO unit repeats five times in the streamwise direction.
        result[i, 0] = np.hypot(x / 10, y / 2)
        result[i, 5] = z + 1e-5
        result[i, 6] = np.degrees(np.arctan2(y / 2, x / 10))
        distance = np.linalg.norm((proxies[reference] - proxies[i]) / sigma, axis=1)
        nearest = np.argsort(distance)[:5]
        weights = 1 / (distance[nearest] + 1e-9)
        cols = [1, 2, 3, 4, 7]
        result[i, cols] = np.average(raw[reference[nearest]][:, cols], axis=0, weights=weights)
    return result


def make_plan(data, run, cfg, conditions_path, order_path=None, estimate_missing=False,
              matched_only=False):
    records = manifest(data, cfg)
    check_descriptors(run, records, cfg)
    cond = read_conditions(conditions_path)
    if matched_only:
        records = [r for r in records if r.task_id in cond]
    ids = [r.task_id for r in records]
    if len(ids) <= cfg.initial:
        raise ValueError("Too few tasks to construct the requested sequence")
    missing = sorted(set(ids) - set(cond))
    if missing and not estimate_missing:
        raise ValueError(f"Missing conditions for IDs {missing}. Supply them or set --estimate-missing.")
    z, c, proxies, counts = [], [], [], []
    for i in ids:
        with np.load(run / "descriptors" / f"{i}.npz") as f:
            z.append(f["z"])
            c.append(cond.get(i, np.full(8, np.nan)))
            proxies.append(f["proxy"])
            counts.append([int(f[k]) for k in ("size", "pool", "n_desc")])
    d = distances(np.stack(z))
    if order_path:
        with open(order_path, newline="", encoding="utf-8-sig") as src:
            supplied = [int(row["task_id"]) for row in csv.DictReader(src)]
        if sorted(supplied) != sorted(ids):
            raise ValueError("Task order must contain every original ID exactly once")
        order = [ids.index(i) for i in supplied]
    else:
        order = nearest_order(d, ids.index(cfg.first_id))
    groups = medoids(d, order[:cfg.initial], cfg.groups)
    by_task = {i: (j, ids[m]) for j, (m, members) in enumerate(groups) for i in members}
    with (run / "initial_groups.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["operator", "anchor_id", "size", "mean_distance", "task_ids"])
        for j, (m, members) in enumerate(groups):
            writer.writerow([j, ids[m], len(members), d[m, members].mean(),
                             " ".join(str(ids[k]) for k in members)])
    with (run / "sequence.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["step", "task_id", "stage", "operator", "anchor_id",
                         "previous_distance", "nodes", "pool", "descriptor", "conditions", "source"])
        for step, i in enumerate(order):
            writer.writerow([step + 1, ids[i], "initial" if step < cfg.initial else "sequential",
                             *by_task.get(i, ("", "")), d[order[step - 1], i] if step else "",
                             *counts[i], "estimated" if ids[i] in missing else "table",
                             records[i].path.relative_to(Path(data).resolve()).as_posix()])
    raw, proxies = np.array(c), np.array(proxies)
    filled = complete_conditions(raw, proxies, order[:cfg.initial])
    with (run / "conditions_used.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["task_id", *CONDITION_COLUMNS, "source"])
        for i, row in zip(ids, filled):
            writer.writerow([i, *row, "estimated" if i in missing else "table"])
    np.savez(run / "plan.npz", ids=ids, z=z, conditions=raw, order=order, proxies=proxies,
             initial=cfg.initial, groups=cfg.groups)
    (run / "settings.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    print(f"{len(ids)} tasks, {cfg.initial} initial, {len(groups)} operators. {run / 'sequence.csv'}")
