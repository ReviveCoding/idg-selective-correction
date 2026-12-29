"""Small regression tests using only checked-in data."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import archives
import check_results
import numpy as np
import pandas as pd
from predict import DirectionFit


class ReleaseTests(unittest.TestCase):
    def test_primary_statistics(self):
        expected_ids = check_results.check_files()
        actual = check_results.calculate(check_results.inputs())
        reported = pd.read_csv(check_results.OUT / "summary/primary.csv").set_index("id")
        self.assertEqual(tuple(actual.index), expected_ids)
        pd.testing.assert_frame_equal(actual, reported[actual.columns], check_exact=False,
                                      rtol=1e-11, atol=1e-13)
        self.assertEqual(actual.index[actual.result == "improves"].tolist(), ["D1", "D2"])

    def test_units_and_weighting(self):
        x = check_results.inputs()
        self.assertEqual({k: len(v) for k, v in x.items()}, {"D": 16, "R": 248, "V": 36, "S": 16})
        self.assertEqual(x["V"].images.sum(), 2268)
        gain = (x["V"].PROB_25 - x["V"].INCUMBENT).sum()
        self.assertAlmostEqual(gain, 15.0)

    def test_invalid_features(self):
        uninitialized = DirectionFit.__new__(DirectionFit)
        for data in (np.zeros((1, 7)), np.zeros((0, 8)), np.full((1, 8), np.nan)):
            with self.assertRaisesRegex(ValueError, "eight finite"):
                uninitialized.predict(data)

    def test_reject_same_size_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unverified.zip"
            with path.open("wb") as f:
                f.truncate(archives.PACKS["direction"]["bytes"])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                archives.verified(path, "direction")

    def test_preserve_existing_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                archives.stage(tmp, {})
        with self.assertRaisesRegex(ValueError, "outside"):
            archives.stage(archives.ROOT / "idg_v17_cloud" / "out", {})


if __name__ == "__main__":
    unittest.main()
