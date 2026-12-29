"""Unit tests for CSV/TSV, JSONL, evalkit JSON, and Study01Ledger loaders."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from pairedstat.loaders import DataLoadError, load_rows


class TestLoaders(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_csv_loader_and_optional_fields(self) -> None:
        path = self.dir / "rows.csv"
        path.write_text(
            "task_id,arm,repeat,passed,cost_usd,stratum,headroom_stopped,unsettled_usd,budget_usd\n"
            "T1,A,1,true,1.25,mod,false,0.0,5.0\n"
            "T1,B,1,0,0.80,mod,yes,0.20,5.0\n"
            "\n"
            "T2,A,1,yes,2.00,bug,,,\n",
            encoding="utf-8",
        )
        rows = load_rows(path)
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[0].passed)
        self.assertEqual(rows[0].stratum, "mod")
        self.assertFalse(rows[0].headroom_stopped)
        self.assertFalse(rows[1].passed)
        self.assertTrue(rows[1].headroom_stopped)
        self.assertAlmostEqual(rows[1].unsettled_usd, 0.20)
        self.assertIsNone(rows[2].budget_usd)

    def test_tsv_and_jsonl_loaders(self) -> None:
        tsv = self.dir / "rows.tsv"
        tsv.write_text("task_id\tarm\trepeat\tpassed\tcost_usd\nT1\tA\t1\t1\t0.5\n", encoding="utf-8")
        self.assertEqual(len(load_rows(tsv)), 1)

        jsonl = self.dir / "rows.jsonl"
        jsonl.write_text(
            json.dumps({"task_id": "T1", "arm": "A", "repeat": 1, "passed": True, "cost_usd": 0.5})
            + "\n\n"
            + json.dumps({"task_id": "T1", "arm": "B", "repeat": 1, "passed": False, "cost_usd": 0.7, "unsettled_usd": 0.3})
            + "\n",
            encoding="utf-8",
        )
        rows = load_rows(jsonl)
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[1].unsettled_usd, 0.3)

    def test_evalkit_json_single_and_multi_arm(self) -> None:
        single = self.dir / "evalkit_single.json"
        single.write_text(
            json.dumps(
                {
                    "repeats": 3,
                    "runs": 6,
                    "passes": 5,
                    "pass_rate": 0.8333,
                    "cases": [
                        {"name": "greets", "passes": 3, "repeats": 3},
                        {"name": "json_out", "passes": 2, "repeats": 3, "total_cost_usd": 0.9},
                    ],
                }
            ),
            encoding="utf-8",
        )
        rows = load_rows(single, arm_name="llama-8b")
        self.assertEqual(len(rows), 6)
        self.assertEqual({r.arm for r in rows}, {"llama-8b"})
        self.assertEqual(sum(1 for r in rows if r.passed), 5)
        self.assertAlmostEqual(sum(r.cost_usd for r in rows), 0.9, places=12)

        multi = self.dir / "evalkit_multi.json"
        multi.write_text(
            json.dumps(
                {
                    "arms": {
                        "A": {"repeats": 2, "cases": [{"name": "c1", "passes": 1, "repeats": 2}]},
                        "B": {"repeats": 2, "cases": [{"name": "c1", "passes": 2, "repeats": 2}]},
                    }
                }
            ),
            encoding="utf-8",
        )
        multi_rows = load_rows(multi)
        self.assertEqual(len(multi_rows), 4)
        self.assertEqual({r.arm for r in multi_rows}, {"A", "B"})

    def test_study01_ledger_loader(self) -> None:
        ledger = self.dir / "ledger.json"
        ledger.write_text(
            json.dumps(
                {
                    "rows": [
                        {
                            "taskNumber": 1,
                            "stratum": "modular_construction",
                            "arm": "A",
                            "repeatIndex": 1,
                            "verifiedCompleted": True,
                            "normalizedCostUSD": 1.5,
                            "budgetUSD": 4.0,
                            "headroomStopped": False,
                            "unsettledUSD": 0.0,
                        },
                        {
                            "taskNumber": 1,
                            "stratum": "modular_construction",
                            "arm": "B",
                            "repeatIndex": 1,
                            "verifiedCompleted": False,
                            "firstVerifiedCompleted": False,
                            "firstCostUSD": 0.4,
                            "normalizedCostUSD": 1.2,
                            "budgetUSD": 4.0,
                            "headroomStopped": True,
                            "unsettledUSD": 0.25,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        rows = load_rows(ledger)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].task_id, "T01")
        self.assertTrue(rows[1].headroom_stopped)
        self.assertAlmostEqual(rows[1].unsettled_usd, 0.25)

        rows_b1 = load_rows(ledger, include_b1=True)
        self.assertEqual(len(rows_b1), 3)
        self.assertEqual(rows_b1[2].arm, "B1")
        self.assertAlmostEqual(rows_b1[2].cost_usd, 0.4)

    def test_loader_error_cases(self) -> None:
        bad_ext = self.dir / "data.xml"
        bad_ext.write_text("<x/>", encoding="utf-8")
        with self.assertRaises(DataLoadError):
            load_rows(bad_ext)

        missing_col = self.dir / "missing.csv"
        missing_col.write_text("task_id,arm,passed\nT1,A,true\n", encoding="utf-8")
        with self.assertRaises(DataLoadError):
            load_rows(missing_col)

        neg_cost = self.dir / "neg.csv"
        neg_cost.write_text("task_id,arm,repeat,passed,cost_usd\nT1,A,1,true,-0.1\n", encoding="utf-8")
        with self.assertRaises(DataLoadError):
            load_rows(neg_cost)

        nan_cost = self.dir / "nan.jsonl"
        nan_cost.write_text('{"task_id":"T1","arm":"A","repeat":1,"passed":true,"cost_usd":NaN}\n', encoding="utf-8")
        with self.assertRaises(DataLoadError):
            load_rows(nan_cost)

        bad_evalkit = self.dir / "bad_evalkit.json"
        bad_evalkit.write_text('{"cases":[{"name":"x","passes":5,"repeats":2}]}', encoding="utf-8")
        with self.assertRaises(DataLoadError):
            load_rows(bad_evalkit)

    def test_overflow_repeat_raises_data_load_error(self) -> None:
        inf_repeat = self.dir / "inf_repeat.jsonl"
        inf_repeat.write_text(
            '{"task_id":"T1","arm":"A","repeat":Infinity,"passed":true,"cost_usd":0.5}\n',
            encoding="utf-8",
        )
        with self.assertRaises(DataLoadError):
            load_rows(inf_repeat)

    def test_unicode_decode_error_raises_data_load_error(self) -> None:
        for ext in (".csv", ".tsv", ".jsonl", ".json"):
            bad = self.dir / f"bad_utf8{ext}"
            bad.write_bytes(b"\xff\xfe\x00\x01")
            with self.assertRaises(DataLoadError, msg=f"expected DataLoadError for {ext}"):
                load_rows(bad)

    def test_unicode_line_separators_do_not_split_rows(self) -> None:
        csv_path = self.dir / "u2028.csv"
        csv_path.write_text(
            'task_id,arm,repeat,passed,cost_usd,stratum\n'
            'T1,A,1,true,0.5,"line\u2028sep\u2029here"\n',
            encoding="utf-8",
        )
        csv_rows = load_rows(csv_path)
        self.assertEqual(len(csv_rows), 1)
        self.assertEqual(csv_rows[0].stratum, "line\u2028sep\u2029here")

        jsonl_path = self.dir / "u2028.jsonl"
        jsonl_path.write_text(
            json.dumps(
                {
                    "task_id": "T1",
                    "arm": "A",
                    "repeat": 1,
                    "passed": True,
                    "cost_usd": 0.5,
                    "stratum": "a\u2028b\u2029c",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        jsonl_rows = load_rows(jsonl_path)
        self.assertEqual(len(jsonl_rows), 1)
        self.assertEqual(jsonl_rows[0].stratum, "a\u2028b\u2029c")


if __name__ == "__main__":
    unittest.main()
