import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from spbokn.align import align, extents, match_rows
from spbokn.data import read_conditions


class AlignmentTests(unittest.TestCase):
    def test_ambiguity_and_order(self):
        spans = np.array([[1., 2., 3.], [4., 5., 6.]])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            match_rows(spans[[0, 0, 1]], spans)
        with self.assertRaisesRegex(ValueError, "no ordered match"):
            match_rows(spans, spans[::-1])
        np.testing.assert_array_equal(match_rows(spans[[0, 1, 0]], spans), [0, 1])

    def test_missing_conditions(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            raw = np.array([
                [.0004, .00025, .0005, .0002, 42, .125, .00074, .003236068],
                [.0003, .00020, .0004, .0003, 24, .175, .00067, .002618034],
                [.0005, .00020, .0003, .0002, 15, .075, .00081, .004472136],
            ])
            table = folder / "table.csv"
            np.savetxt(table, raw[[0, 2]], delimiter=",")
            conditions = raw[:, [7, 0, 1, 2, 3, 6, 4, 5]]
            for task_id, span in zip((1, 8, 10), extents(conditions)):
                np.savez(folder / f"{task_id}.npz", proxy=np.r_[span, np.zeros(5)])
            self.assertEqual(align(table, folder, folder, expected=3), [8])
            rows = read_conditions(folder / "conditions.csv")
            np.testing.assert_array_equal(rows[1], conditions[0])
            np.testing.assert_array_equal(rows[10], conditions[2])
            with (folder / "missing.csv").open() as f:
                missing, = csv.DictReader(f)
            self.assertEqual(missing["task_id"], "8")
            for name in ("D1_A", "D2_A", "D1_B", "D2_B", "U0"):
                self.assertEqual(missing[name], "")
            for name, k in (("L_tot", 0), ("D_tot", 5), ("alpha", 6)):
                self.assertAlmostEqual(float(missing[name]), conditions[1, k])
            with (folder / "alignment.csv").open() as f:
                self.assertEqual([r["source_row"] for r in csv.DictReader(f)], ["1", "", "2"])


if __name__ == "__main__":
    unittest.main()
