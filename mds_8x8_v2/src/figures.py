"""Rebuild the manuscript figures from E3 and E9 tables without fitting or synthesis."""

import argparse
import hashlib
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import PercentFormatter

from protocol import BUDGETS, C4, C8, ML, MODELS, RESULT, np, pd

WIDTH = 178 / 25.4
INK, GRAY, RULE = "#142738", "#485966", "#CED7DF"
BLUE, ORANGE = "#006C9B", "#B44E0D"
FOCUS = ["Directional", "Adaptive"]
COLORS = {"Direct": INK, "Directional": BLUE, "Adaptive": ORANGE}
MARK = {"Direct": "o", "Directional": "s", "Adaptive": "^"}
STROKE = {"Direct": "-", "Directional": (0, (4, 1.8)), "Adaptive": (0, (1.3, 1.35))}
FAMS = ["hadamard", "circulant", "hc", C4, C8]
NAMES = ["Hadamard", "Circulant", "Hadamard–Cauchy", "Cauchy", "Cauchy"]
DIMS = ["8×8 · 8 bit"] * 3 + ["4×4 · 4 bit", "4×4 · 8 bit"]
LABELS = dict(
    zip(
        MODELS,
        [
            "Direct XOR",
            "OCSVM",
            "Isolation Forest",
            "LOF",
            "ECOD",
            "COPOD",
            "Deep SVDD",
            "QCAD",
            *FOCUS,
        ],
    )
)
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRAY,
    "axes.linewidth": 0.6,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "path",
    "svg.hashsalt": "mds-v2",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
}
CAPTIONS = {
    "fig1_models": """Relative change in mean best Paar1 gate count against Direct XOR at a 1% synthesis budget. Each method selects 10 of 1,000 matrices. Values are 100 times the difference of the two means divided by the Direct XOR mean. Negative values favor the model. Asterisks denote two-sided paired sign-flip tests on gate-count differences with Holm-adjusted p < 0.05 across 45 contrasts. The tests include increases as well as reductions. Each contrast averages five training seeds within a pool before inference.""",
    "fig2_budget": """Probability of selecting a matrix tied for the minimum Paar1 count in a pool of 1,000, averaged over pools and five training seeds. Markers indicate the five evaluated budgets. The vertical guide marks the primary budget of ten calls. All panels use the same axes. Curves can overlap when the two methods select equivalent candidates. The Hadamard–Cauchy result is based on only six pools.""",
    "fig3_paired": """Paired difference in the best Paar1 count at ten synthesis calls per 1,000 candidates. Points are mean differences over pools after averaging five seeds. Bars show pointwise 95% percentile intervals from 20,000 bootstrap draws stratified by field representation. The rightmost column gives Holm-adjusted two-sided sign-flip p-values for the full family of 45 contrasts. The intervals are unadjusted. The six Hadamard–Cauchy pools permit only 64 sign assignments. Results for these pools are exploratory.""",
}


def load_tables(src):
    primary = src / "E9_primary.csv"
    summary = src / "E3_summary.csv"
    if not summary.is_file():
        summary = src / "Paar1_summary.csv"
    a = pd.read_csv(primary).set_index(["family", "model"])
    b = pd.read_csv(summary).set_index(["family", "model", "budget"])
    if (
        not a.index.is_unique
        or not b.index.is_unique
        or set(a.index) != set(pd.MultiIndex.from_product([FAMS, ML]))
        or set(b.index) != set(pd.MultiIndex.from_product([FAMS, MODELS, BUDGETS]))
    ):
        raise ValueError("Incomplete model, dataset or budget grid")
    if (
        not np.isfinite(a[["best", "direct", "delta", "lo", "hi", "holm", "groups"]])
        .all()
        .all()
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


def heatmap(a):
    fig = plt.figure(figsize=(WIDTH, 3.93))
    ax = fig.add_axes([0.163, 0.196, 0.827, 0.672])
    models = FOCUS + [m for m in ML if m not in FOCUS]
    z = a.change_pct.unstack().loc[FAMS, models].T
    cmap = LinearSegmentedColormap.from_list(
        "effect", ["#003953", "#99CDE1", "#F6F8FA", "#ECC09F", "#993F08"]
    )
    lim = max(1, np.ceil(np.abs(z.to_numpy()).max() / 5) * 5)
    image = ax.imshow(z, aspect="auto", cmap=cmap, norm=Normalize(-lim, lim))
    ax.set_xticks(range(5), [n + "\n" + d for n, d in zip(NAMES, DIMS)])
    ax.set_yticks(range(9), [LABELS[m] for m in models])
    ax.tick_params(
        length=0,
        top=True,
        bottom=False,
        labeltop=True,
        labelbottom=False,
        pad=6,
        labelcolor=INK,
    )
    ax.spines[:].set_visible(False)
    for x in np.arange(0.5, 4, 1):
        ax.axvline(x, color="white", lw=1.4)
    for y in np.arange(0.5, 8, 1):
        ax.axhline(y, color="white", lw=1.4)
    for j, f in enumerate(FAMS):
        for i, m in enumerate(models):
            v = z.at[m, f]
            txt = (f"{v:+.2f}" if abs(v) >= 0.005 else "0.00").replace("-", "−")
            if a.at[(f, m), "holm"] < 0.05:
                txt += "*"
            rgb = np.array(cmap(image.norm(v))[:3])
            linear = np.where(
                rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
            )
            lum = linear @ np.array([0.2126, 0.7152, 0.0722])
            ax.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=8.6,
                color="white" if lum < 0.179 else "#07121A" if lum > 0.21 else "black",
            )
    cax = fig.add_axes([0.32, 0.102, 0.52, 0.027])
    bar = fig.colorbar(
        image, cax=cax, orientation="horizontal", ticks=np.linspace(-lim, lim, 7)
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, pad=2)
    fig.text(
        0.58,
        0.014,
        "Change in mean best Paar1 gate count relative to Direct XOR (%)",
        ha="center",
    )
    return fig


def budget(a, b):
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.14))
    fig.subplots_adjust(
        left=0.108, bottom=0.155, top=0.898, right=0.982, hspace=0.61, wspace=0.26
    )
    for i, (ax, f) in enumerate(zip(axes.flat, FAMS)):
        n = int(a.at[(f, "Directional"), "groups"])
        ax.set_title(
            f"({chr(97 + i)})  {NAMES[i]}", fontsize=8.3, fontweight="bold", pad=15
        )
        ax.text(
            0.5,
            1.048,
            f"{DIMS[i]}  ·  {n} pools",
            transform=ax.transAxes,
            ha="center",
            fontsize=7.6,
            color=GRAY,
        )
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 50, 100], ["1", "5", "10", "50", "100"])
        ax.minorticks_off()
        ax.set_xlim(0.83, 127)
        ax.set_ylim(-0.04, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.tick_params(labelleft=(i % 3 == 0), labelsize=7.6)
        ax.grid(axis="y", lw=0.48, color=RULE)
        ax.axvline(10, color="#97A6B2", lw=0.7, ls=(0, (2, 2)))
        for m in ["Direct", *FOCUS]:
            g = b.loc[(f, m)].sort_index()
            ax.plot(
                g.index.to_numpy() * 1000,
                g.hit,
                marker=MARK[m],
                ms=4.2 if m == "Direct" else 3.7,
                markerfacecolor="white" if m != "Directional" else BLUE,
                markeredgewidth=0.85,
                label=LABELS[m],
                lw=1.25,
                ls=STROKE[m],
                color=COLORS[m],
            )
    key = axes.flat[-1]
    key.axis("off")
    key.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="center",
        frameon=False,
        handlelength=3.2,
        labelspacing=1.0,
        fontsize=8.5,
    )
    fig.text(
        0.012, 0.525, "Pool minimum reached", rotation=90, va="center", fontsize=8.5
    )
    fig.text(
        0.54,
        0.027,
        "Paar1 synthesis calls per 1,000 candidates (log scale)",
        ha="center",
        fontsize=8.5,
    )
    return fig


def forest(a):
    fig = plt.figure(figsize=(WIDTH, 4.23))
    ax = fig.add_axes([0.368, 0.14, 0.31, 0.766])
    ax.set_ylim(11.9, -0.65)
    view = a.loc[pd.IndexSlice[:, FOCUS], :]
    left = min(0, view.lo.min())
    right = max(0, view.hi.max())
    pad = max(1, 0.055 * (right - left))
    ax.set_xlim(left - pad, right + pad)
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    ax.tick_params(axis="x", labelsize=7.7)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=RULE, lw=0.45)
    ax.axvline(0, lw=1, color=GRAY)

    def text(x, y, s, **kwargs):
        ax.text(
            x,
            y,
            s,
            transform=ax.get_yaxis_transform(),
            va="center",
            clip_on=False,
            **kwargs,
        )

    for x, title, align in [
        (-1.16, "Dataset", "left"),
        (-0.484, "Model", "left"),
        (0.5, "Difference in XOR gates", "center"),
        (1.43, "Mean [95% CI]", "center"),
        (1.99, "Holm p", "right"),
    ]:
        text(x, -1.31, title, ha=align, fontweight="bold", fontsize=8.1)
    for i, f in enumerate(FAMS):
        y = i * 2.6
        n = int(a.at[(f, "Directional"), "groups"])
        text(-1.16, y, NAMES[i] if f != "hc" else "Hadamard–Cauchy", fontsize=7.8)
        text(-1.16, y + 1, f"{DIMS[i]}  ·  n = {n}", fontsize=7.3, color=GRAY)
        for j, m in enumerate(FOCUS):
            r = a.loc[(f, m)]
            text(-0.484, y + j, m, fontsize=7.9, color=COLORS[m])
            ax.plot([r.lo, r.hi], [y + j] * 2, color=COLORS[m], lw=1.25)
            ax.plot(r.delta, y + j, marker=MARK[m], color=COLORS[m], ms=4.4)
            s = f"{r.delta:.2f} [{r.lo:.2f}, {r.hi:.2f}]".replace("-", "−")
            text(1.43, y + j, s, ha="center", fontsize=7.45)
            text(
                1.99,
                y + j,
                "<0.001" if r.holm < 0.001 else f"{r.holm:.3f}",
                ha="right",
                fontsize=7.55,
            )
        ax.axhline(y - 0.81, xmin=-1.16, xmax=1.99, color=RULE, lw=0.6, clip_on=False)
    fig.text(
        0.523,
        0.018,
        "Negative values favor ML    ·    Positive values favor Direct XOR",
        ha="center",
        fontsize=8,
    )
    return fig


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
            [lambda: heatmap(a), lambda: budget(a, b.sort_index()), lambda: forest(a)],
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
