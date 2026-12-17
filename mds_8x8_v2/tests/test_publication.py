"""Guard the default notebook route and check scientific figure inputs."""

from pathlib import Path
import os
import sys
import subprocess
import unittest
from unittest.mock import patch
import nbformat
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import figures as fg
import protocol
import synthesis
import paper


class Publication(unittest.TestCase):
    def test_fresh_default(self):
        env = os.environ.copy()
        env.pop("MDS_BP_SCOPE", None)
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import protocol as p; assert p.BP_SCOPE=='off' and p.OUT.name=='e1_e9_no_bp'",
            ],
            cwd=ROOT / "src",
            env=env,
            check=True,
        )

    def test_off_notebook(self):
        notebook = nbformat.read(next(ROOT.glob("09_*.ipynb")), as_version=4)
        with (
            patch.object(protocol, "BP_SCOPE", "off"),
            patch.object(synthesis, "plan", return_value=fg.pd.DataFrame()) as plan,
            patch.object(synthesis, "compare") as compare,
            patch.object(synthesis, "complete_pool") as full,
            patch.object(paper, "report") as report,
        ):
            env = {"display": lambda *args: None}
            for c in notebook.cells[2:-1]:
                exec(c.source, env)
            compare.assert_called_once_with(plan.return_value, "paar2")
            full.assert_not_called()
            report.assert_not_called()

    def test_table_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = fg.pd.DataFrame(
                [
                    dict(
                        family=f,
                        model=m,
                        best=10,
                        direct=10,
                        delta=0,
                        lo=0,
                        hi=0,
                        holm=1,
                        groups=6,
                    )
                    for f in fg.FAMS
                    for m in fg.ML
                ]
            )
            b = fg.pd.DataFrame(
                [
                    dict(family=f, model=m, budget=k, best=10, hit=0)
                    for f in fg.FAMS
                    for m in fg.MODELS
                    for k in fg.BUDGETS
                ]
            )
            a.to_csv(root / "E9_primary.csv", index=False)
            b.to_csv(root / "E3_summary.csv", index=False)
            self.assertEqual(len(fg.load_tables(root)[0]), 45)
            a.at[0, "best"] = 9
            a.to_csv(root / "E9_primary.csv", index=False)
            with self.assertRaises(ValueError):
                fg.load_tables(root)
