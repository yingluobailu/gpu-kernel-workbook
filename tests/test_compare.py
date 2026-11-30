import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from workbook.compare import compare_files, main


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.before = Path(tmp.name, "before.json")
        self.after = Path(tmp.name, "after.json")
        row = {"experiment": "pitch", "problem": "02", "backend": "cuda", "dims": [4, 8, 8],
               "elements": 32, "samples_us": [10, 40, 20], "median_us": 999}
        self.report = {"schema_version": 1, "gpu": "test", "sm": 86, "timing": "cuda_graph_external_events",
                       "platform": "Windows", "python": "3.11", "implementation": "reference",
                       "seed": 343, "samples": 3, "warmup": 5, "results": [row]}
        self.before.write_text(json.dumps(self.report), encoding="utf-16")

    def test_matches_by_key_and_recomputes_quantiles(self):
        second = dict(self.report["results"][0], dims=[4, 8, 9])
        self.report["results"].append(second)
        self.before.write_text(json.dumps(self.report), encoding="utf-16")
        self.report["results"].reverse()
        self.report["results"][1]["samples_us"] = [5, 10, 20]
        self.after.write_text(json.dumps(self.report), encoding="utf-8")
        _, _, changes = compare_files(self.before, self.after)
        self.assertEqual([c["dims"] for c in changes], [(4, 8, 8), (4, 8, 9)])
        self.assertEqual(changes[0]["before_us"], [12, 20, 36])
        self.assertEqual(changes[0]["speedup"], 2)
        self.assertEqual(changes[0]["change_pct"], -50)

    def test_rejects_incompatible_measurements(self):
        for field, value in (("gpu", "other"), ("sm", 89), ("seed", 12), ("timing", "wall")):
            with self.subTest(field=field):
                self.after.write_text(json.dumps(dict(self.report, **{field: value})), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, field):
                    compare_files(self.before, self.after)

    def test_rejects_duplicate_incomplete_or_invalid_samples(self):
        row = self.report["results"][0]
        for rows in ([], [row, row], [dict(row, dims=[4, 8, 7])], [dict(row, samples_us=[2, 3])],
                     [dict(row, samples_us=[1, 0, 5])], [dict(row, samples_us=[1, 2, float("nan")])],
                     [dict(row, elements=31)]):
            with self.subTest(rows=rows):
                self.after.write_text(json.dumps(dict(self.report, results=rows)), encoding="utf-8")
                with self.assertRaises(ValueError):
                    compare_files(self.before, self.after)

    def test_slowdown_threshold_is_strict_and_optional(self):
        slower = copy.deepcopy(self.report)
        slower["results"][0]["samples_us"] = [25, 25, 25]
        self.after.write_text(json.dumps(slower), encoding="utf-8")
        paths = [str(self.before), str(self.after)]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(paths), 0)
            self.assertEqual(main([*paths, "--fail-above", "25"]), 0)
            self.assertEqual(main([*paths, "--fail-above", "24"]), 1)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main([*paths, "--fail-above", "nan"])
        self.assertEqual(error.exception.code, 2)
