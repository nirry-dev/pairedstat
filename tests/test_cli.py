"""End-to-end CLI tests for ``pairedstat``."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from pairedstat import __version__
from pairedstat.cli import main


class TestCLI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.csv_path = self.dir / "study.csv"
        lines = ["task_id,arm,repeat,passed,cost_usd,stratum,headroom_stopped,unsettled_usd,budget_usd"]
        for t in range(1, 13):
            stratum = "modular" if t <= 6 else "bug_repair"
            a_pass = t <= 3
            b_pass = t <= 5
            c_pass = t <= 7
            d_pass = t <= 8
            e_pass = t <= 11
            lines.append(f"T{t:02d},A,1,{a_pass},1.20,{stratum},false,0.0,3.0")
            lines.append(f"T{t:02d},B,1,{b_pass},0.90,{stratum},{str(not b_pass and t == 12).lower()},0.0,3.0")
            lines.append(f"T{t:02d},C,1,{c_pass},1.00,{stratum},false,0.0,3.0")
            lines.append(f"T{t:02d},D,1,{d_pass},1.05,{stratum},false,0.0,3.0")
            lines.append(f"T{t:02d},E,1,{e_pass},1.10,{stratum},false,0.0,3.0")
        self.csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_compare_formats_and_determinism(self) -> None:
        out_md_1 = io.StringIO()
        out_md_2 = io.StringIO()
        argv = [
            "compare",
            str(self.csv_path),
            "--contrasts",
            "E:A,C:B,D:C,E:D",
            "--boot",
            "500",
            "--seed",
            "0x1234",
            "--format",
            "markdown",
        ]
        with redirect_stdout(out_md_1):
            rc1 = main(argv)
        with redirect_stdout(out_md_2):
            rc2 = main(argv)
        self.assertEqual(rc1, 0)
        self.assertEqual(rc2, 0)
        self.assertEqual(out_md_1.getvalue(), out_md_2.getvalue())
        self.assertIn("`E - A`", out_md_1.getvalue())
        self.assertIn("Comp./$100", out_md_1.getvalue())

        out_tex = io.StringIO()
        with redirect_stdout(out_tex):
            rc_tex = main(argv[:-1] + ["latex"])
        self.assertEqual(rc_tex, 0)
        self.assertIn(r"\toprule", out_tex.getvalue())
        self.assertIn(r"\bottomrule", out_tex.getvalue())

        out_json = io.StringIO()
        with redirect_stdout(out_json):
            rc_json = main(argv[:-1] + ["json"])
        self.assertEqual(rc_json, 0)
        payload = json.loads(out_json.getvalue())
        self.assertEqual(len(payload["contrasts"]), 4)
        self.assertEqual(len(payload["economics"]), 5)
        self.assertTrue(payload["contrasts"][0]["rejected"])

    def test_summary_zero_pass_arm(self) -> None:
        z_csv = self.dir / "zero.csv"
        z_csv.write_text(
            "task_id,arm,repeat,passed,cost_usd\n"
            "T1,Z,1,false,2.0\n"
            "T2,Z,1,false,3.0\n",
            encoding="utf-8",
        )
        out_md = io.StringIO()
        with redirect_stdout(out_md):
            rc = main(["summary", str(z_csv), "--boot", "200"])
        self.assertEqual(rc, 0)
        self.assertIn("| inf | 0.00 |", out_md.getvalue())

        out_json = io.StringIO()
        with redirect_stdout(out_json):
            rc_j = main(["summary", str(z_csv), "--boot", "200", "--format", "json"])
        self.assertEqual(rc_j, 0)
        data = json.loads(out_json.getvalue())
        self.assertTrue(data["economics"][0]["cpvc_infinite"])
        self.assertEqual(data["economics"][0]["completions_per_100_usd"], 0.0)

    def test_module_invocation_version(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "pairedstat", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout.strip(), f"pairedstat {__version__}")

    def test_error_exit_codes(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err):
            rc = main(["compare", str(self.dir / "missing.csv"), "--contrasts", "E:A"])
        self.assertEqual(rc, 2)

        err2 = io.StringIO()
        with redirect_stderr(err2):
            rc2 = main(["compare", str(self.csv_path), "--contrasts", "Z:A"])
        self.assertEqual(rc2, 2)


if __name__ == "__main__":
    unittest.main()
