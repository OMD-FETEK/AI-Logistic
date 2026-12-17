"""Rebuild the manuscript figures from E3 and E9 tables without fitting or synthesis."""

import argparse
import hashlib
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from protocol import BUDGETS, C4, C8, MODELS, RESULT, np, pd

FAMS = ["hadamard", "circulant", "hc", C4, C8]
LABELS = ["Hadamard", "Circulant", "HC", "Cauchy 4", "Cauchy 8"]
NAMES = [
    {
        "Direct": "Direct XOR",
        "DeepSVDD": "Deep SVDD",
        "IForest": "Isolation Forest",
    }.get(m, m)
    for m in MODELS
]
CAPTIONS = {
    "Fig1_paired_differences": "Paired mean gate differences from Direct XOR and pointwise 95% bootstrap intervals. Each panel has its own horizontal scale. Negative differences favor the named model. Filled circles mark two-sided tests with Holm-adjusted p < 0.05 across all 45 contrasts.",
    "Fig2_hit_rates": "Share of shortlists containing a pool minimum in percent, averaged over pools and seeds. Each panel covers the same ten methods at five budgets. The six HC pools give coarse estimates. The outlined column marks ten calls.",
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.left": False,
    "axes.spines.right": False,
    "axes.spines.bottom": False,
    "text.color": "#142331",
    "xtick.color": "#293b46",
    "ytick.color": "#1c2b38",
}


def load_tables(src):
    primary = src / "E9_primary.csv"
    summary = src / "E3_summary.csv"
    a = pd.read_csv(primary).set_index(["family", "model"])
    b = pd.read_csv(summary).set_index(["family", "model", "budget"])
    if (
        not a.index.is_unique
        or not b.index.is_unique
        or set(a.index) != set(pd.MultiIndex.from_product([FAMS, MODELS[1:]]))
        or set(b.index) != set(pd.MultiIndex.from_product([FAMS, MODELS, BUDGETS]))
    ):
        raise ValueError("Incomplete model, dataset or budget grid")
    if (
        not np.isfinite(a[["best", "direct", "delta", "lo", "hi", "holm", "groups"]])
        .all()
        .all()
        or not a.holm.between(0, 1).all()
        or not (a.lo <= a.hi).all()
        or not np.isfinite(b.best).all()
        or not b.hit.between(0, 1).all()
    ):
        raise ValueError("Missing measurements or invalid rates")
    for (f, m), r in a.iterrows():
        if not np.allclose(
            [r.best, r.direct, r.delta],
            [
                b.at[(f, m, 0.01), "best"],
                b.at[(f, "Direct", 0.01), "best"],
                r.best - r.direct,
            ],
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError(f"Inconsistent E3 and E9 inputs for {f} {m}")
    a["change_pct"] = a.delta * 100 / a.direct
    return a, b, [primary, summary]


def forest(a):
    d = a.reset_index()
    ms, names, fs, ns = (
        MODELS,
        NAMES,
        FAMS,
        LABELS[:3] + ["Cauchy 4-bit", "Cauchy 8-bit"],
    )
    f, axs = plt.subplots(
        1,
        5,
        figsize=(6.5, 2.55),
        gridspec_kw={
            "left": 0.152,
            "right": 0.996,
            "bottom": 0.184,
            "top": 0.89,
            "wspace": 0.10,
        },
    )
    for j, (a, fam, t, lim, ticks) in enumerate(
        zip(
            axs,
            fs,
            ns,
            [(-79, 9), (-36, 5), (-47, 51), (-1.2, 4.25), (-1.5, 9)],
            [[-60, -30, 0], [-30, -15, 0], [-30, 0, 30], [0, 1, 2, 3], [0, 4, 8]],
        )
    ):
        bounds = d[d.family == fam]
        if bounds.lo.min() < lim[0] or bounds.hi.max() > lim[1]:
            lim = (min(lim[0], bounds.lo.min() - 1), max(lim[1], bounds.hi.max() + 1))
        a.set_title(t, fontsize=7.8, weight="bold", pad=5)
        a.set_ylim(8.5, -0.5)
        a.set_xlim(*lim)
        a.set_xticks(ticks)
        a.axvline(0, c="#687783", lw=0.7, zorder=2)
        for x in (3.5, 5.5, 7.5):
            a.axhline(x, color="#b6c7cb", lw=0.45)
        a.set_yticks(range(9), names[1:] if not j else [""] * 9)
        a.tick_params(axis="both", length=0, pad=2.8)
        a.tick_params(axis="x", labelsize=7.2)
        for i, m in enumerate(ms[1:]):
            e = d[(d.family == fam) & (d.model == m)].iloc[0]
            if i % 2 == 0:
                a.axhspan(i - 0.5, i + 0.5, color="#f0f3f5", zorder=0)
            co = "#00665f" if e.delta < 0 else "#a14616"
            if abs(e.delta) < 1e-7:
                co = "#465866"
            a.plot([e.lo, e.hi], [i, i], color=co, lw=1.2, zorder=3)
            a.plot(
                e.delta,
                i,
                "o",
                markersize=4,
                color=co,
                markerfacecolor=co if e.holm < 0.05 else "white",
                markeredgewidth=1,
                zorder=4,
            )
    f.text(0.56, 0.025, "Difference in gates from Direct XOR", ha="center", size=8)
    return f


def budget(a, b):
    ms, names, fs = MODELS, NAMES, FAMS
    b = b.reset_index()
    counts = [int(a.at[(fam, MODELS[1]), "groups"]) for fam in FAMS]
    f = plt.figure(figsize=(6.50, 7.18))
    cmap = LinearSegmentedColormap.from_list(
        "hit", ["#f6f9fc", "#c6e3e5", "#7dbfbd", "#166c71", "#0d3551"]
    )
    assert (
        len(b) == 250
        and not b.duplicated(["family", "model", "budget"]).any()
        and b.hit.between(0, 1).all()
    )
    ns = ["Hadamard", "Circulant", "Hadamard–Cauchy", "Cauchy, 4-bit", "Cauchy, 8-bit"]
    for j, (fam, t, n) in enumerate(zip(fs, ns, counts)):
        sub = (
            b[b.family == fam]
            .pivot(index="model", columns="budget", values="hit")
            .loc[ms]
            * 100
        )
        assert list(sub.columns) == [0.001, 0.005, 0.01, 0.05, 0.1]
        y = 0.721 - j // 2 * 0.325
        a = f.add_axes([0.159 + 0.427 * (j % 2), y, 0.407, 0.242])
        a.imshow(sub, vmin=0, vmax=100, cmap=cmap, aspect="auto")
        a.set_ylim(9.5, -0.5)
        a.set_title(t + "  (" + str(n) + " pools)", weight="bold", fontsize=8.15, pad=4)
        a.set_yticks(range(10), names if j % 2 == 0 else [""] * 10, fontsize=7.8)
        a.set_xticks(range(5), ["1", "5", "10", "50", "100"], fontsize=7.6)
        a.tick_params(axis="both", length=0, pad=2.4)
        for i in range(10):
            for x in range(5):
                z = sub.iloc[i, x]
                clr = cmap(z / 100)
                light = 0.2126 * clr[0] + 0.7152 * clr[1] + 0.0722 * clr[2]
                a.text(
                    x,
                    i,
                    ("%.1f" % z if z >= 0.05 or z == 0 else "<0.1"),
                    ha="center",
                    va="center",
                    fontsize=7.65,
                    color="white" if light < 0.52 else "#102832",
                    fontweight="bold" if x == 2 else "normal",
                )
        for edge in [0.5, 4.5, 6.5, 8.5]:
            a.axhline(edge, lw=0.59, color="white")
        a.get_xticklabels()[2].set_weight("bold")
        a.add_patch(
            Rectangle(
                (1.5, -0.5),
                1,
                10,
                fill=False,
                edgecolor="#1a4054",
                lw=0.7,
                clip_on=False,
            )
        )
        a.set_xlabel("Synthesis calls", labelpad=1.3, fontsize=7.55)
    ax = f.add_axes([0.594, 0.253, 0.375, 0.018])
    bar = mpl.colorbar.ColorbarBase(
        ax,
        cmap=cmap,
        norm=Normalize(0, 100),
        orientation="horizontal",
        ticks=[0, 25, 50, 75, 100],
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=7.7, pad=2)
    f.text(0.594, 0.289, "Pool minimum retrieved (%)", weight="bold", fontsize=8.5)
    for i, txt in enumerate(
        [
            "Each pool contains 1,000 matrices.",
            "The outlined column shows the",
            "primary budget of ten calls.",
            "",
            "Rows follow the method families",
            "in Table 3. All panels use the",
            "same scale.",
        ]
    ):
        f.text(0.594, 0.193 - 0.0216 * i, txt, fontsize=8.05)
    return f


def render(src=RESULT, out=None):
    src = Path(src)
    out = Path(out) if out else src / "figures"
    out.mkdir(parents=True, exist_ok=True)
    a, b, files = load_tables(src)
    a.to_csv(out / "effects.csv")
    b.to_csv(out / "budgets.csv")
    (out / "input_sha256.txt").write_text(
        "".join(
            hashlib.sha256(f.read_bytes()).hexdigest() + "  " + f.name + "\n"
            for f in files
        )
    )
    (out / "captions.md").write_text(
        "\n\n".join(f"## {k}\n\n{v}" for k, v in CAPTIONS.items()) + "\n"
    )
    with mpl.rc_context(STYLE):
        for name, fn in zip(
            CAPTIONS,
            [lambda: forest(a), lambda: budget(a, b)],
        ):
            fig = fn()
            for ext in ["pdf", "svg", "png"]:
                fig.savefig(
                    out / (name + "." + ext),
                    dpi=600 if ext == "png" else 144,
                    metadata={"Creator": "MDS study"} if ext != "png" else None,
                )
            plt.close(fig)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=RESULT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(render(args.results, args.out))
