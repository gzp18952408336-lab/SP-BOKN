import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from spbokn.data import CONDITION_COLUMNS, build_manifest, load_task, read_conditions


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.csv = self.root / "1-100" / "Results_10.csv"
        self.csv.parent.mkdir()
        self.data = np.random.default_rng(18).random((1000, 9))
        self.write(self.data)

    def write(self, data):
        with self.csv.open("w", encoding="utf-8") as f:
            f.write(f"% Nodes,{len(data)}\n% Length unit,m\n")
            f.write("% x,y,z,u3 (m/s),v3 (m/s),w3 (m/s),p3 (Pa),c2 (mol/m^3),spf3.U (m/s)\n")
            np.savetxt(f, data, delimiter=",")

    def test_raw_files_and_order(self):
        (self.root / "Results_10_pre.csv").write_text("0,0,0")
        (self.root / "Results_2.csv").write_bytes(self.csv.read_bytes())
        records = build_manifest(self.root, expected=2)
        self.assertEqual([r.task_id for r in records], [2, 10])
        order = self.root / "order.csv"
        order.write_text("task_id\n10\n2\n")
        self.assertEqual(build_manifest(self.root, order=order, expected=2), records[::-1])
        with self.assertRaises(ValueError):
            build_manifest(self.root, order=[2, 2], expected=2)
        (self.root / "Results_10.csv").write_bytes(self.csv.read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_manifest(self.root, expected=2)

    def test_disjoint_splits_cache_and_precision(self):
        record, = build_manifest(self.root, expected=1)
        cache = self.root / "cache"
        task = load_task(record, cache, desc_count=50)
        self.assertIsInstance(task.x, np.memmap)
        np.testing.assert_array_equal(task.x, self.data[:, :3])
        np.testing.assert_array_equal(task.q, self.data[:, 3:8])
        parts = [task.pool, task.cons, task.val_task, task.val_op, task.val_new, task.test]
        self.assertEqual(list(map(len, parts)), [600, 100, 50, 50, 50, 150])
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(1000))
        self.assertEqual(len(set(task.desc)), 50)
        self.assertTrue(set(task.desc) <= set(task.pool))
        with patch("spbokn.data._read_csv", side_effect=AssertionError):
            other = load_task(record, cache, desc_count=50)
        np.testing.assert_array_equal(other.desc, task.desc)
        np.testing.assert_array_equal(other.val_new, task.val_new)
        subset = load_task(record, cache, max_points=200, desc_count=15)
        np.testing.assert_array_equal(subset.q, self.data[subset.row_ids, 3:8])
        np.testing.assert_array_equal(subset.lo, task.lo)
        np.testing.assert_array_equal(subset.hi, task.hi)

    def test_conditions_and_held_out_values(self):
        record, = build_manifest(self.root, expected=1)
        task = load_task(record, desc_count=40)
        self.assertTrue(task.is_proxy)
        self.data[np.setdiff1d(task.row_ids, task.desc), 3:] += 200
        self.write(self.data)
        changed = load_task(record, desc_count=40)
        np.testing.assert_array_equal(task.cond, changed.cond)
        np.testing.assert_array_equal(task.desc, changed.desc)
        path = self.root / "conditions.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task_id", *CONDITION_COLUMNS])
            writer.writerow([7, *range(3, 11)])
            writer.writerow([10, *range(1, 9)])
        actual = load_task(record, conditions=read_conditions(path), desc_count=40)
        self.assertFalse(actual.is_proxy)
        np.testing.assert_array_equal(actual.cond, np.arange(1, 9))
        with self.assertRaises(KeyError):
            load_task(record, conditions={}, desc_count=40)

    def test_bad_observations(self):
        record, = build_manifest(self.root, expected=1)
        self.data[79, 5] = np.nan
        self.write(self.data)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            load_task(record, desc_count=40)


if __name__ == "__main__":
    unittest.main()
