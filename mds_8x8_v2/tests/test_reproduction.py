"""Run outside the study output tree. Exercise all three binary dimensions."""

import itertools
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import dataset, study, synthesis, protocol
from datasets import hc_exclusions, HC_RESERVED, cauchy_stream, hc_rows, xy_signature
from cohorts import ANCHORS, expand
from circuits import binary, circuit, verify
from protocol import CELLS, C4, C8, MODELS, SEEDS, bits, order, np, pd
from stats import paired, holm


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        for module in (study, dataset):
            cls.enterClassContext(patch.object(module, "BIN", cls.work))
        study.build()
        for name in ("density", "paar2"):
            subprocess.run(
                [
                    "c++",
                    "-O3",
                    "-std=c++17",
                    str(study.HERE / (name + ".cpp")),
                    "-o",
                    str(cls.work / name),
                ],
                check=True,
            )

    def native(self, tool, p, h):
        import io

        raw = subprocess.check_output([self.work / tool, p], input=h + "\n", text=True)
        return pd.read_csv(io.StringIO(raw)).iloc[0]

    def check_map(self, g, h):
        m = binary(h, g.f)
        n = len(m)
        self.assertEqual(n, g.order * bits(g.f))
        self.assertTrue(g.lib.mds(bytes.fromhex(h)))
        self.assertFalse(g.lib.mds(bytes([1]) * (g.order**2)))
        feat = self.native("features", g.f, h)
        label = self.native("paar_all", g.f, h)
        share = self.native("sharing", g.f, h)
        self.assertEqual(self.native("density", g.f, h).W, int(m.sum()))
        self.assertEqual(feat.W, int(m.sum()))
        self.assertEqual(int(m.sum()) - n, label.direct)
        self.assertEqual(verify(circuit(m), m, 0), label.paar)
        pairs = (m.T @ m)[np.triu_indices(n, 1)]
        self.assertEqual(share.reuse_peak, pairs.max())
        self.assertAlmostEqual(share.reuse_mean, pairs.mean())
        self.assertTrue(np.isfinite(share).all())
        return m, label

    def test_published(self):
        for p, uid, f, row, direct, paar in ANCHORS:
            with self.subTest(uid=uid):
                _, cost = self.check_map(
                    dataset.Generator(p), expand(f, bytes.fromhex(row)).hex()
                )
                self.assertEqual(cost.direct, direct)
                if paar is not None:
                    self.assertEqual(cost.paar, paar)

    def test_cauchy(self):
        for p, f in CELLS:
            if order(f) != 4:
                continue
            g = dataset.Generator(p, 4)
            for h, k, x, y, _ in itertools.islice(cauchy_stream(p, g, "paper"), 2):
                a, b = bytes.fromhex(x), bytes.fromhex(y)
                self.assertEqual(len(set(a + b)), 8)
                self.assertEqual(
                    k, xy_signature([v ^ 3 for v in b[::-1]], [v ^ 3 for v in a])
                )
                for i, v in enumerate(bytes.fromhex(h)):
                    self.assertEqual(g.m[v][a[i // 4] ^ b[i % 4]], 1)
                self.check_map(g, h)

    def test_hc(self):
        for p in ["11b", "1c3"]:
            g = dataset.Generator(p)
            self.assertEqual(len(hc_exclusions(p, g)), HC_RESERVED)
            rows = hc_rows(g)
            self.assertEqual(len(rows), 11811)
            if p == "11b":
                self.assertIn(
                    bytes(sorted(bytes.fromhex("0102068c30fb87c4"))),
                    {bytes(sorted(r)) for _, r in rows},
                )
            for basis, row in rows[::2900]:
                self.check_map(g, expand("hc", row).hex())

    def test_synthesis(self):
        for n in [16, 32, 64]:
            m = np.eye(n, dtype=int)
            m[:, 0] = 1
            if n == 16:
                h = next(cauchy_stream("13", dataset.Generator("13", 4), "paper"))[0]
                m = binary(h, "13")
            raw = f"1\n{n} {n}\n" + "\n".join(" ".join(map(str, r)) for r in m) + "\n"
            slp = subprocess.check_output(
                [self.work / "paar2", "4096"], text=True, input=raw
            )
            count = verify(slp, m, 0)
            self.assertGreater(count, 0)
            self.assertLessEqual(count, int(m.sum()) - n)

    def test_paar2_queue_and_replay(self):
        rows = []
        for p in ("13", "19"):
            h = next(cauchy_stream(p, dataset.Generator(p, 4), "paper"))[0]
            rows.append(
                dict(
                    id="row-" + p,
                    field=p,
                    matrix_hex=h,
                    paar=self.native("paar_all", p, h).paar,
                )
            )
        with (
            patch.object(synthesis, "BIN", self.work),
            patch.object(synthesis, "RESULT", self.work / "results"),
            patch.object(protocol, "RESULT", self.work / "results"),
        ):
            synthesis.RESULT.mkdir(exist_ok=True)
            jobs = pd.DataFrame(rows)
            first = synthesis.run_jobs(jobs)
            with patch.object(
                synthesis.sp,
                "check_output",
                side_effect=AssertionError("unexpected repeat"),
            ):
                replay = synthesis.run_jobs(jobs)
            pd.testing.assert_frame_equal(first, replay)
            self.assertTrue(first.nodes.le(protocol.P2_NODES).all())

    def test_plan(self):
        self.assertEqual(len(CELLS), 10)
        self.assertEqual(len(MODELS), 10)
        self.assertEqual(len(SEEDS), 5)
        self.assertEqual(
            {(order(f), bits(p)) for p, f in CELLS}, {(4, 4), (4, 8), (8, 8)}
        )
        self.assertEqual({f for p, f in CELLS if order(f) == 4}, {C4, C8})
        a = pd.Series(
            [-1.0] * 6,
            index=pd.MultiIndex.from_product(
                [["11b", "1c3"], range(3)], names=["field", "pool"]
            ),
        )
        self.assertEqual(paired(a, "hc")["p_flip"], 2 / 64)
        np.testing.assert_allclose(holm([0.02, 0.01, 1]), [0.04, 0.03, 1])
