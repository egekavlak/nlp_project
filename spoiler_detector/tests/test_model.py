"""Run from the repo root:  python -m unittest discover -s spoiler_detector/tests -v"""
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from spoiler_detector.model import (Config, SpoilerDetector, choose_threshold, decode_rating,  # noqa: E402
                                    operating_points, prepare)


def synthetic(n=1200, seed=0):
    rnd = random.Random(seed)
    pos = "great amazing wonderful loved brilliant".split()
    neg = "awful boring terrible waste bad".split()
    neutral = "the movie film acting story scenes music director cast plot".split()
    spoil = "dies killed ending twist reveals murderer dream ghost".split()
    texts, ys, rs = [], [], []
    for _ in range(n):
        s, r = int(rnd.random() < 0.3), rnd.randint(1, 10)
        w = [rnd.choice(neutral) for _ in range(rnd.randint(15, 40))]
        w += [rnd.choice(pos if r >= 6 else neg) for _ in range(4)]
        if s:
            w += [rnd.choice(spoil) for _ in range(3)]
        rnd.shuffle(w)
        texts.append(" ".join(w)); ys.append(s); rs.append(r)
    return texts, np.array(ys), np.array(rs)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texts, cls.y, cls.r = synthetic()
        cls.det = SpoilerDetector.train(cls.texts[:800], cls.y[:800], cls.r[:800], Config(min_df=1, max_features=5000))
        cls.det.calibrate(cls.texts[800:1000], cls.y[800:1000], cls.r[800:1000])

    def test_learns_signal(self):
        res = self.det.evaluate(self.texts[1000:], self.y[1000:], self.r[1000:])
        self.assertGreater(res["spoiler"]["auc"], 0.9)
        self.assertLess(res["rating"]["mae"], 3.0)

    def test_predict_format(self):
        out = self.det.predict(["the hero dies at the ending twist", ""])
        self.assertEqual(set(out[0]), {"spoiler_probability", "is_spoiler", "rating", "rating_expected", "warnings"})
        self.assertTrue(1 <= out[0]["rating"] <= 10)
        self.assertIn("bos_metin", out[1]["warnings"])
        self.assertEqual(self.det.predict([]), [])

    def test_warnings(self):
        self.assertIn("cok_kisa", self.det.warnings_for("great movie"))
        w = self.det.warnings_for("bu film gercekten cok guzeldi oyunculuk harikaydi kesinlikle izleyin")
        self.assertTrue(any(x.startswith("dusuk_kelime_kapsami") for x in w))

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.det.save(d)
            det2 = SpoilerDetector.load(d)
            t = self.texts[1000:1050]
            self.assertEqual(self.det.predict(t), det2.predict(t))
            self.assertTrue(path.endswith("model.joblib"))

    def test_mask_keyword(self):
        self.assertEqual(prepare(["No SPOILERS here, spoiler free"], True)[0].split(), ["No", "here,", "free"])
        self.assertIn("spoiler", prepare(["a spoiler"], False)[0])


class TestHelpers(unittest.TestCase):
    def test_threshold_target_precision(self):
        y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
        p = np.linspace(0.1, 0.9, 8)
        thr, info = choose_threshold(y, p, 0.99)
        self.assertTrue(info["achievable"])
        self.assertTrue(((p >= thr) <= y.astype(bool)).all())          # no false positive at this threshold
        thr2, info2 = choose_threshold(y, p)
        self.assertEqual(info2["rule"], "max_f1")
        ops = operating_points(y, p, y, p, targets=(0.5, 1.01))
        self.assertTrue(ops[0]["achievable"]); self.assertFalse(ops[1]["achievable"])

    def test_decode_median(self):
        probs = np.array([[0.4, 0.0, 0.0, 0.6], [0.6, 0.0, 0.0, 0.4]])
        cls = np.array([1, 2, 3, 10])
        self.assertEqual(decode_rating(probs, cls, "argmax").tolist(), [10, 1])
        self.assertEqual(decode_rating(probs, cls, "median").tolist(), [10, 1])
        self.assertEqual(decode_rating(np.array([[0.3, 0.3, 0.4, 0.0]]), cls, "median").tolist(), [2])


class TestCLI(unittest.TestCase):
    """End-to-end: train (with an external run to compare), evaluate, predict, on synthetic data."""

    def test_pipeline(self):
        texts, y, r = synthetic(1500, seed=1)
        with tempfile.TemporaryDirectory() as d:
            data = os.path.join(d, "reviews.json")
            with open(data, "w") as f:
                f.write("\n".join(json.dumps({"review_text": t, "is_spoiler": bool(s), "rating": int(q)})
                                  for t, s, q in zip(texts, y, r)))
            out = os.path.join(d, "model")
            run = lambda *args: subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True)  # noqa: E731
            p = run("spoiler_detector.train", "--data", data, "--train-size", "700", "--c-grid", "1,4",
                    "--rating-c-grid", "1", "--min-df", "1", "--out", out)
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            rep = json.load(open(os.path.join(out, "report.json")))
            self.assertEqual(rep["sizes"]["train"], 700)
            self.assertEqual(len(rep["spoiler_candidates"]), 4)                     # 2 C x 2 masks
            self.assertTrue(os.path.exists(os.path.join(out, "report.md")))
            p = run("spoiler_detector.evaluate", "--model", out, "--json")
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            ev = json.loads(p.stdout)
            self.assertAlmostEqual(ev["spoiler"]["auc"], rep["final"]["test"]["spoiler"]["auc"], places=6)
            csv = os.path.join(d, "in.csv")
            with open(csv, "w") as f:
                f.write("text\nthe hero dies at the ending\ngreat acting and music\n")
            p = run("spoiler_detector.predict", "--model", out, "--input", csv, "--output", os.path.join(d, "o.jsonl"))
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            self.assertEqual(sum(1 for _ in open(os.path.join(d, "o.jsonl"))), 2)


if __name__ == "__main__":
    unittest.main()
