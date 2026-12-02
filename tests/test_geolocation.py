"""Correctness tests for the geolocation pipeline: distance maths, conformal coverage, splits.

No training and no corpus.
    py -3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.conformal import evaluate as conformal_evaluate  # noqa: E402
from src.conformal import predict_sets, calibrate  # noqa: E402
from src.data import make_splits  # noqa: E402
from src.geo import accuracy_at, geoscore, haversine_km, summarise  # noqa: E402


def fake_rows(n_cities: int = 20, per_city: int = 4) -> list[dict]:
    rows = []
    for c in range(n_cities):
        for i in range(per_city):
            rows.append(
                {
                    "image_id": f"c{c:02d}_{i}",
                    "lat": float(c) + 0.001 * i,
                    "lon": 10.0 + float(c),
                    "country": "AA",
                    "continent": "EU",
                    "region": "R0",
                    "city": f"city{c:02d}",
                    "user": f"u{c:02d}",
                    "path": f"images.npy#{c * per_city + i}",
                }
            )
    return rows


def blob(n: int, n_cls: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_cls, n)
    logits = rng.normal(0.0, 0.3, (n, n_cls))
    logits[np.arange(n), y] += 3.0
    return logits, y


class TestGeoMath(unittest.TestCase):
    def test_haversine_known_distances(self):
        self.assertAlmostEqual(float(haversine_km(0.0, 0.0, 0.0, 0.0)), 0.0, places=6)
        # one degree of latitude is ~111.19 km
        self.assertAlmostEqual(float(haversine_km(0.0, 0.0, 1.0, 0.0)), 111.19, delta=0.05)
        # on a sphere a degree of longitude at the equator is the same length as a degree of latitude
        self.assertAlmostEqual(float(haversine_km(0.0, 0.0, 0.0, 1.0)), 111.19, delta=0.05)
        a = haversine_km(10.0, 20.0, -5.0, 100.0)
        b = haversine_km(-5.0, 100.0, 10.0, 20.0)
        self.assertAlmostEqual(float(a), float(b), places=9)

    def test_haversine_is_vectorised(self):
        d = haversine_km(np.array([0.0, 1.0]), 0.0, np.array([1.0, 1.0]), 0.0)
        self.assertEqual(np.asarray(d).shape, (2,))
        self.assertAlmostEqual(float(d[0]), 111.19, delta=0.05)
        self.assertAlmostEqual(float(d[1]), 0.0, places=6)

    def test_geoscore(self):
        self.assertAlmostEqual(float(geoscore(0.0)), 5000.0)
        self.assertAlmostEqual(float(geoscore(1492.7)), 5000.0 / np.e, places=6)
        self.assertGreater(float(geoscore(10.0)), float(geoscore(1000.0)))

    def test_accuracy_at_and_summary(self):
        err = np.array([10.0, 100.0, 1000.0])
        acc = accuracy_at(err)
        self.assertAlmostEqual(acc["acc@25km"], 1 / 3)
        self.assertAlmostEqual(acc["acc@200km"], 2 / 3)
        self.assertAlmostEqual(acc["acc@750km"], 2 / 3)
        self.assertAlmostEqual(acc["acc@2500km"], 1.0)
        summary = summarise(err)
        self.assertEqual(summary["n"], 3)
        self.assertAlmostEqual(summary["median_km"], 100.0)
        self.assertGreater(summary["geoscore"], 0.0)


class TestConformal(unittest.TestCase):
    def test_coverage_reaches_the_target_on_separable_data(self):
        val_logits, val_y = blob(600, 8, seed=0)
        test_logits, test_y = blob(600, 8, seed=1)
        rep = conformal_evaluate(val_logits, val_y, test_logits, test_y, alpha=0.1)
        self.assertEqual(rep["target_coverage"], 0.9)
        self.assertGreaterEqual(rep["coverage"], 0.85)  # split-conformal is approximate at n=600
        self.assertLessEqual(rep["mean_set_size"], 8)
        self.assertGreaterEqual(rep["mean_set_size"], 1.0)

    def test_sets_contain_top1_and_grow_with_the_quantile(self):
        logits, _ = blob(50, 5, seed=2)
        small = predict_sets(logits, 0.4)
        large = predict_sets(logits, 0.95)
        top1 = np.argsort(-logits, axis=1)[:, 0].tolist()
        for i in range(len(top1)):
            self.assertIn(top1[i], small[i])
            self.assertGreaterEqual(len(large[i]), len(small[i]))
        q_small = calibrate(logits, np.argmax(logits, axis=1), alpha=0.9)
        self.assertLessEqual(q_small, calibrate(logits, np.argmax(logits, axis=1), alpha=0.05))


class TestSplits(unittest.TestCase):
    def test_cities_are_disjoint_across_splits(self):
        rows = fake_rows()
        cfg = {"group": "city", "test_frac": 0.25, "val_frac": 0.15, "buffer_km": 0.0, "seed": 0}
        with tempfile.TemporaryDirectory() as td:
            splits = make_splits(rows, cfg, td)
            groups = {k: {r["city"] for r in v} for k, v in splits.items()}
            self.assertTrue(groups["train"])
            self.assertTrue(groups["val"])
            self.assertTrue(groups["test"])
            for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
                self.assertFalse(groups[a] & groups[b], f"{a}/{b} city leak")
            self.assertEqual(sum(len(v) for v in splits.values()), len(rows))

    def test_buffer_drops_held_out_images_at_a_training_location(self):
        rows = fake_rows()
        # a held-out-city image sitting exactly on a training coordinate must be discarded
        rows.append(
            {
                "image_id": "dupe",
                "lat": 0.0,
                "lon": 10.0,
                "country": "AA",
                "continent": "EU",
                "region": "R0",
                "city": rows[-1]["city"],
                "user": rows[-1]["user"],
                "path": "images.npy#999",
            }
        )
        cfg = {"group": "city", "test_frac": 0.25, "val_frac": 0.15, "buffer_km": 50.0, "seed": 0}
        with tempfile.TemporaryDirectory() as td:
            splits = make_splits(rows, cfg, td)
            kept = {r["image_id"] for v in splits.values() for r in v}
            self.assertNotIn("dupe", kept)


if __name__ == "__main__":
    unittest.main()
