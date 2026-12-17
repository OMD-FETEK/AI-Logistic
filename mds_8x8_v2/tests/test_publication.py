"""Regression tests for the source-only study and the manuscript exports."""

from itertools import combinations
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import evaluation
import figures as fg
import protocol
import report
import synthesis
from ties import tie_stats


class Publication(unittest.TestCase):
    def test_source_and_scope(self):
        files = protocol.source_files()
        self.assertTrue(
            all(
                p.is_file() and p.suffix in {".md", ".txt", ".py", ".cpp", ".ipynb"}
                for p in files
            )
        )
        self.assertEqual(protocol.MODELS, ["Direct", *protocol.DETECTORS, "Adaptive"])
        self.assertEqual(len(set(protocol.MODELS)), 10)
        self.assertEqual(
            sum(sum(protocol.SPLITS[f]) for _, f in protocol.CELLS), 849622
        )
        self.assertEqual(sum(protocol.SPLITS[f][-1] for _, f in protocol.CELLS), 626000)
        self.assertEqual(protocol.P2_NODES, 4096)

    def test_notebooks(self):
        paths = sorted(ROOT.glob("[0-9][0-9]_*.ipynb"))
        self.assertEqual([p.name[:2] for p in paths], [f"{i:02}" for i in range(1, 10)])
        for i, path in enumerate(paths, 1):
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            self.assertIn(f"begin({i})", notebook.cells[1].source)
            self.assertIn(f"complete({i})", notebook.cells[-1].source)
            for c in notebook.cells:
                if c.cell_type == "code":
                    compile(c.source, path.name, "exec")
        with (
            patch.object(synthesis, "plan", return_value=fg.pd.DataFrame()) as plan,
            patch.object(synthesis, "compare") as compare,
            patch.object(report, "tables") as tables,
        ):
            env = {"display": lambda *args: None, "print": lambda *args: None}
            for c in notebook.cells[2:-1]:
                exec(c.source, env)
            compare.assert_called_once_with(plan.return_value)
            tables.assert_called_once_with(protocol.RESULT, protocol.RESULT / "tables")

    def test_score_seal(self):
        with patch.object(protocol, "filelock") as seal:
            evaluation.seal_scores()
            name, paths = seal.call_args.args
            self.assertEqual(name, "blind")
            self.assertEqual(len(set(paths)), 71)
            self.assertTrue(all("labels" not in p.name for p in paths))
            for p, f in protocol.CELLS:
                for seed in protocol.SEEDS:
                    self.assertIn(protocol.DATA / f"main_{p}_{f}_{seed}.pkl", paths)

    def test_uniform_ties_against_enumeration(self):
        costs = [7, 3, 5, 3, 9]
        tie = [0, 3, 1, 4, 2]
        for direct in ([1] * 5, [1, 2, 2, 2, 3], [1, 3, 2, 3, 4]):
            for k in range(1, 6):
                values = tie_stats(direct, costs, tie, k)
                order = sorted(range(5), key=lambda i: (direct[i], tie[i]))
                limit = direct[order[k - 1]]
                fixed = [i for i in order if direct[i] < limit]
                boundary = [i for i in order if direct[i] == limit]
                best = [
                    min(costs[i] for i in fixed + list(subset))
                    for subset in combinations(boundary, k - len(fixed))
                ]
                self.assertEqual(
                    values["fixed_direct"], min(costs[i] for i in order[:k])
                )
                self.assertEqual(values["optimistic"], min(best))
                self.assertAlmostEqual(values["expected_direct"], sum(best) / len(best))
                self.assertAlmostEqual(
                    values["expected_hit"], best.count(min(costs)) / len(best)
                )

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
                    for m in fg.MODELS[1:]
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
