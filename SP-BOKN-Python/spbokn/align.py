"""按原始任务顺序与三轴跨度核对无编号的 SWRO 工况表。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .data import CONDITION_COLUMNS


def read_table(path: Path) -> np.ndarray:
    # 原表前八列为四个丝径、夹角、入口速度、总厚度和单元长度。
    raw = np.loadtxt(path, delimiter=",", usecols=range(8), ndmin=2, encoding="utf-8-sig")
    if not len(raw) or not np.isfinite(raw).all() or (raw <= 0).any():
        raise ValueError(f"{path}: invalid SWRO parameters")
    return raw[:, [7, 0, 1, 2, 3, 6, 4, 5]]


def extents(conditions: np.ndarray) -> np.ndarray:
    length = conditions[:, 0]
    angle = np.deg2rad(conditions[:, 6])
    return np.column_stack((
        10 * length * np.cos(angle), 2 * length * np.sin(angle), conditions[:, 5] - 1e-5,
    ))


def _earliest(observed, predicted, tolerance):
    indices = []
    j = 0
    for row, target in enumerate(predicted, 1):
        while j < len(observed) and np.max(np.abs(observed[j] - target)) >= tolerance:
            j += 1
        if j == len(observed):
            raise ValueError(f"no ordered match for source row {row}")
        indices.append(j)
        j += 1
    return np.asarray(indices, dtype=int)


def match_rows(observed, predicted, tolerance=1e-7):
    """正反向匹配相同才接受对应关系。"""
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive")
    for values in (observed, predicted):
        if (values.ndim != 2 or values.shape[1] != 3 or not len(values)
                or not np.isfinite(values).all() or np.any(values <= 0)):
            raise ValueError("expected positive finite xyz extents")
    first = _earliest(observed, predicted, tolerance)
    last = len(observed) - 1 - _earliest(observed[::-1], predicted[::-1], tolerance)[::-1]
    if not np.array_equal(first, last):
        ambiguous = np.flatnonzero(first != last) + 1
        raise ValueError(f"ambiguous source rows: {ambiguous.tolist()}")
    return first


def align(table: Path, descriptors: Path, out: Path, *, expected=970, tolerance=1e-7):
    files = sorted((p for p in descriptors.glob("*.npz") if p.stem.isdecimal()),
                   key=lambda p: int(p.stem))
    ids = [int(p.stem) for p in files]
    if len(ids) != expected or len(set(ids)) != len(ids):
        raise ValueError(f"expected {expected} unique task descriptors, found {len(set(ids))}")
    spans = []
    for path in files:
        with np.load(path, allow_pickle=False) as src:
            spans.append(src["proxy"][:3])
    observed = np.stack(spans)
    conditions = read_table(table)
    predicted = extents(conditions)
    positions = match_rows(observed, predicted, tolerance)
    source = {pos: i for i, pos in enumerate(positions)}
    missing = []
    out.mkdir(parents=True, exist_ok=True)
    with (
        (out / "conditions.csv").open("w", encoding="utf-8", newline="") as matched_file,
        (out / "missing.csv").open("w", encoding="utf-8", newline="") as missing_file,
        (out / "alignment.csv").open("w", encoding="utf-8", newline="") as log_file,
    ):
        matched, gaps, log = map(csv.writer, (matched_file, missing_file, log_file))
        for writer in (matched, gaps):
            writer.writerow(["task_id", *CONDITION_COLUMNS])
        log.writerow(["task_id", "source_row", "status", "extent_x_m", "extent_y_m",
                      "extent_z_m", "max_abs_error_m"])
        for j, task_id in enumerate(ids):
            xyz = observed[j]
            if j in source:
                i = source[j]
                matched.writerow([task_id, *conditions[i]])
                error = np.max(np.abs(xyz - predicted[i]))
                log.writerow([task_id, i + 1, "matched", *xyz, error])
            else:
                # 缺行仅反算 L_tot、D_tot 和 alpha。
                x, y, z = xyz
                length = round(float(np.hypot(x / 10, y / 2)), 9)
                thickness = round(float(z + 1e-5), 9)
                angle = round(float(np.rad2deg(np.arctan2(y / 2, x / 10))), 6)
                gaps.writerow([task_id, length, "", "", "", "", thickness, angle, ""])
                log.writerow([task_id, "", "missing", *xyz, ""])
                missing.append(task_id)
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--descriptors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected", type=int, default=970)
    parser.add_argument("--tolerance", type=float, default=1e-7, help="Absolute tolerance in metres")
    args = parser.parse_args()
    missing = align(**vars(args))
    print(f"Matched {args.expected - len(missing)}/{args.expected}. Missing task IDs: {missing}")


if __name__ == "__main__":
    main()
