"""Side-by-side helpers for the QSVDD (fixed QCNN) and QAS (searched ansatz) pipelines.

Used by notebooks/03_comparacoes_figuras.ipynb (and mean_ci by classical_analysis). Labels
follow engine.common.figures.LANG.

The thesis figures are drawn for LaTeX (abnTeX2, \\textwidth = 16 cm, Arial 12 pt): every figure
is created at its final size (FULL_WIDTH or HALF_WIDTH = 0.48 \\textwidth) with constrained
layout and saved without bbox cropping, so it enters with \\includegraphics[width=\\textwidth]
(or 0.48\\textwidth) unscaled and its 9 pt Arial reads at 9 pt. Inside the image there are only
axis labels, ticks, discreet panel letters and at most one compact legend; titles, statistics
and the meaning of reference lines go to the caption (engine.common.figures.assert_clean).

House style: colour = model family (FAMILY_COLORS), marker = register (REGISTERS: 8 qubits filled
circle, 6 qubits open square), several seeds = box plot (box = 1st-3rd quartile, line = median,
whiskers = min-max, WHISKERS) with every seed as a small jittered point, single runs = one marker.
Decimal comma on every axis (comma_axes).
"""

import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from engine.common import figures as xfig

_L = {
    "auc":       {"pt": "AUC de teste", "en": "Test AUC"},
    "fpr":       {"pt": "Taxa de falsos positivos", "en": "False positive rate"},
    "tpr":       {"pt": "Taxa de verdadeiros positivos", "en": "True positive rate"},
}


def _t(key):
    return _L[key][xfig.LANG]


# ----------------------------------------------------------------------
# circuit resources
# ----------------------------------------------------------------------
def _resources(qnode, *args, **kwargs):
    r = qml.specs(qnode)(*args, **kwargs)["resources"]
    return dict(gates=int(r.num_gates), cnots=int(r.gate_types.get("CNOT", 0)), depth=int(r.depth))


def qsvdd_resources(latent_dim=9, n_qubits=8):
    """Gate count, CNOTs and depth of the QSVDD QCNN (AmplitudeEmbedding counted as 1 gate)."""
    from engine.qsvdd.circuit import get_qnode
    from engine.qsvdd.config import N_PARAMS

    res = _resources(get_qnode(n_qubits), np.ones(2 ** n_qubits) / 2 ** (n_qubits / 2),
                     np.zeros(N_PARAMS), latent_dim)
    return dict(model="QSVDD (QCNN)", arch="SU(4) QCNN", n_qubits=n_qubits, n_params=N_PARAMS,
                readout=latent_dim, **res)


def qas_resources(arch, n_qubits=8, n_layers=2):
    """The same counts for a searched architecture string such as "37-200"."""
    from engine.qas.model import CircuitModel

    model = CircuitModel(qml.device("default.qubit", wires=n_qubits), n_qubits, 1, n_layers, arch)
    res = _resources(model._qnode, np.ones(2 ** n_qubits) / 2 ** (n_qubits / 2),
                     np.zeros((n_layers, n_qubits)), n_qubits=n_qubits, n_encode_layers=1,
                     n_layers=n_layers, arch=tuple(model.arch))
    return dict(model="QAS", arch=arch, n_qubits=n_qubits, n_params=n_layers * n_qubits,
                readout=n_qubits, **res)


# ======================================================================
# house style of the thesis figures
# ======================================================================
# palette, widths, fonts and rcParams live in engine.common.style (shared with every figure of the
# project); re-exported here because notebook 03 reads them as CMP.<name>
from engine.common.style import (BAND, CATEGORICAL, CLASS_COLORS, CLASS_LS, DPI, FAMILY_COLORS,  # noqa: E402,F401
                                 FONT_PT, FULL_WIDTH, GRID, HALF_WIDTH, INK, INK_2, INK_3, LETTER_PT,
                                 REF_LS, SMALL_PT, TEXT_WIDTH_CM, THESIS_RC, CommaFormatter, comma_axes,
                                 fmt_g, fmt_num, thesis_figure, use_thesis_style)

#: Register -> marker. Shape AND fill differ, so the two survive grayscale print.
REGISTERS = {
    8: dict(marker="o", filled=True, pt="8 qubits (pixels 16×16)", en="8 qubits (16×16 pixels)"),
    6: dict(marker="s", filled=False, pt="6 qubits (features 8×8)", en="6 qubits (8×8 features)"),
}

AUC_LIM = (0.40, 1.00)                        # the AUC range of every AUC figure whose data fit in it
AUC_LIM_FULL = (0.0, 1.00)                    # the others (c = 0 untrained, opposite direction: AUC < 0.4)
WHISKERS = (0, 100)                           # whiskers = min and max (10 seeds: no outliers)


def register_label(n_qubits):
    return REGISTERS[n_qubits][xfig.LANG]


def _pt():
    return xfig.LANG == "pt"


def _marker_kw(n_qubits, color, size=12):
    r = REGISTERS[n_qubits]
    return dict(marker=r["marker"], s=size, color=color if r["filled"] else "white",
                edgecolors=color, linewidths=0.8, zorder=4)


def _register_handle(n_qubits, color=INK_2):
    r = REGISTERS[n_qubits]
    return plt.Line2D([], [], ls="", color=color, marker=r["marker"], markersize=5,
                      markerfacecolor=color if r["filled"] else "white", markeredgecolor=color,
                      label=register_label(n_qubits))


def _family_patch(family, label):
    c = FAMILY_COLORS[family]
    return Patch(facecolor=(*to_rgb(c), 0.22), edgecolor=c, lw=1.1, label=label)


def _no_grid(ax):
    ax.grid(False)


def register_tag(n_qubits):
    """Short register name next to a panel letter: "8qb", "6qb"."""
    return f"{n_qubits}qb"


def panel_letters(axes, start=0, registers=None):
    """(a), (b), ... at the top left of each axes: the only title a thesis figure has. registers:
    one n_qubits (or None) per axes, when each panel is one register: "(a) 8qb", "(b) 6qb"."""
    registers = registers or [None] * len(axes)
    for k, (ax, reg) in enumerate(zip(axes, registers)):
        tag = f"({chr(97 + start + k)})" + ("" if reg is None else f" {register_tag(reg)}")
        ax.set_title(tag, loc="left", fontsize=LETTER_PT, fontweight="bold", pad=3)


def _check_inside(values, lim, what):
    """Raise if any plotted value falls outside the axis range (a clipped seed would be invisible)."""
    v = np.concatenate([np.atleast_1d(np.asarray(x, float)).ravel() for x in values])
    v = v[~np.isnan(v)]
    if len(v) and (v.min() < lim[0] or v.max() > lim[1]):
        raise ValueError(f"{what}: data in [{v.min():.3f}, {v.max():.3f}] outside the axis range {lim}")


def _box(ax, pos, values, family, n_qubits=8, width=0.32, horizontal=False, rng=None,
         point_size=10):
    """The house box plot of per-seed values at `pos`: box = quartiles, line = median, whiskers =
    min-max, every seed a small point with light jitter; a single value is one marker, no box."""
    v = np.asarray(values, dtype=float).ravel()
    v = v[~np.isnan(v)]
    c = FAMILY_COLORS[family]
    rng = rng if rng is not None else np.random.default_rng(0)
    if len(v) == 1:
        xy = (v, [pos]) if horizontal else ([pos], v)
        ax.scatter(*xy, **_marker_kw(n_qubits, c, 26))
        return
    filled = REGISTERS[n_qubits]["filled"]
    ax.boxplot([v], positions=[pos], widths=width, whis=WHISKERS, patch_artist=True,
               showfliers=False, manage_ticks=False,
               orientation="horizontal" if horizontal else "vertical",
               medianprops=dict(color=INK, lw=1.3), whiskerprops=dict(color=c, lw=1),
               capprops=dict(color=c, lw=1),
               boxprops=dict(facecolor=(*to_rgb(c), 0.22) if filled else "white", edgecolor=c, lw=1.1))
    j = pos + rng.uniform(-0.22 * width, 0.22 * width, len(v))
    xy = (v, j) if horizontal else (j, v)
    ax.scatter(*xy, **_marker_kw(n_qubits, c, point_size))


# ----------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------
def mean_ci(values, n_boot=10_000, seed=0, level=95):
    """(mean, lo, hi): percentile bootstrap CI of the mean; lo = hi = mean when n < 2."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return float(v.mean()), float(v.mean()), float(v.mean())
    boot = np.random.default_rng(seed).choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [(100 - level) / 2, 100 - (100 - level) / 2])
    return float(v.mean()), float(lo), float(hi)


def unpaired_diff(a, b, n_boot=10_000, seed=0):
    """mean(b) - mean(a) with a 95 % bootstrap CI (independent resampling of each group) and
    the two-sided Mann-Whitney p-value."""
    from scipy.stats import mannwhitneyu

    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boot = (rng.choice(b, (n_boot, len(b))).mean(1) - rng.choice(a, (n_boot, len(a))).mean(1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(delta=float(b.mean() - a.mean()), ci_lo=float(lo), ci_hi=float(hi),
                p_mannwhitney=float(mannwhitneyu(b, a).pvalue), n_a=len(a), n_b=len(b))


def describe(values):
    """n, mean, sd (ddof=1), 95 % bootstrap CI, min, max of per-seed values."""
    v = np.asarray(values, dtype=float)
    m, lo, hi = mean_ci(v)
    return dict(n=len(v), mean=m, sd=float(v.std(ddof=1)) if len(v) > 1 else np.nan,
                ci_lo=lo, ci_hi=hi, min=float(v.min()), max=float(v.max()))


MDD_Z = 2.8016     # z(0.975) + z(0.80): two-sided alpha = 0.05, 80 % power


def min_detectable_diff(a, b, z=MDD_Z):
    """Smallest difference of means detectable with 80 % power at two-sided alpha = 0.05 (normal
    approximation, independent groups): z * sqrt(sd_a**2 / n_a + sd_b**2 / n_b), sd with ddof=1."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(z * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def auc_ci_hanley(auc, n_pos, n_neg, z=1.959964):
    """(lo, hi): Hanley & McNeil (1982) 95 % CI of one AUC from the class counts of the test set.

    This is the test-set sampling error of a single AUC (how far it may sit from the population
    AUC), which a CI over seeds does not contain. Two models scored on the same images have a
    smaller, correlated uncertainty in their difference, so it is not a test between models.
    """
    a = float(auc)
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    var = (a * (1 - a) + (n_pos - 1) * (q1 - a * a) + (n_neg - 1) * (q2 - a * a)) / (n_pos * n_neg)
    se = float(np.sqrt(var))
    return a - z * se, a + z * se


def spearman_critical(n, alpha=0.05):
    """|rho| below which a Spearman correlation over n pairs has two-sided p >= alpha
    (t approximation, the one scipy.stats.spearmanr uses)."""
    from scipy.stats import t

    tc = t.ppf(1 - alpha / 2, n - 2)
    return float(tc / np.sqrt(n - 2 + tc ** 2))


def head_to_head_stats(a, b, paired=False):
    """B - A: mean difference with its 95 % bootstrap CI, p-value and a 'who wins' measure.

    Unpaired: Mann-Whitney p and the probability of superiority P(B > A) = U / (n_a n_b) (ties
    count half), i.e. the chance that a random seed of B beats a random seed of A.
    Paired (same seeds, same order): Wilcoxon p and the number of seeds where B > A."""
    from scipy.stats import mannwhitneyu

    a, b = np.asarray(a, float), np.asarray(b, float)
    if paired:
        from engine.qsvdd.experiments import paired_stats

        s = paired_stats(a, b)
        return dict(delta=float(s["delta"]), ci_lo=float(s["ci_lo"]), ci_hi=float(s["ci_hi"]),
                    p=float(s["p_wilcoxon"]), wins=int(s["wins_data"]), losses=int((b < a).sum()),
                    n=int(s["n"]), paired=True)
    s = unpaired_diff(a, b)
    u = mannwhitneyu(b, a).statistic
    return dict(delta=s["delta"], ci_lo=s["ci_lo"], ci_hi=s["ci_hi"], p=s["p_mannwhitney"],
                p_sup=float(u / (len(a) * len(b))), n_a=len(a), n_b=len(b), paired=False)


# ----------------------------------------------------------------------
# loaders: every number comes from a finished registry run or a pinned pipeline folder
# ----------------------------------------------------------------------
def load_qsvdd(prefix="", runs_dir=None):
    """Everything the 03 notebook needs from one QSVDD register (prefix "" = 8q, "6q-" = 6q).

    Multi-seed numbers come from the per_seed table of the latest q1-multiseed summary run
    (one row per seed, so a seed rerun in the index is never counted twice).
    """
    from engine.qsvdd import load as L

    def per_seed(name):
        try:
            run_id = L.latest_run_id(f"{name}-summary", runs_dir, prefix)
        except LookupError:
            return None, None
        return L.load_table(run_id, "per_seed", runs_dir), run_id

    out = {}
    out["multiseed"], out["multiseed_id"] = per_seed("q1-multiseed")
    out["multiseed_n200"], out["multiseed_n200_id"] = per_seed("q1-multiseed-n200")
    out["q1_id"], out["q1"] = L.load_q1(runs_dir, prefix)
    out["controls_id"] = L.latest_run_id("classical-controls", runs_dir, prefix)
    out["controls"] = L.load_table(out["controls_id"], "controls", runs_dir)
    for q, fn in (("q2", L.load_q2), ("q3", L.load_q3), ("q4", L.load_q4), ("q5", L.load_q5)):
        out[q] = fn(runs_dir, prefix=prefix)[1]
    out["q6"], out["q6_refit"] = L.load_q6(runs_dir, prefix=prefix)
    return out


def qsvdd_run_ids(q):
    """Every registry run id a load_qsvdd() result was built from."""
    ids = {q["multiseed_id"], q["q1_id"], q["controls_id"]}
    ids |= set(q["multiseed"]["run_id"])
    if q["multiseed_n200"] is not None:
        ids |= {q["multiseed_n200_id"], *q["multiseed_n200"]["run_id"]}
    for key in ("q2", "q3", "q4", "q5"):
        ids |= set(q[key]["run_id"])
    for runs in q["q6"].values():
        ids |= {r["run_id"] for r in runs}
    return {i for i in ids if isinstance(i, str)}


def qsvdd_histories(per_seed, runs_dir=None):
    """history.csv (step, loss, val_auc) of every run of a per_seed table, in its row order."""
    from engine.qsvdd import load as L

    return [L.load_artifacts(rid, runs_dir)["history"] for rid in per_seed["run_id"]]


def provenance(run_ids, runs_dir=None):
    """Index rows of run_ids (status, git sha, dirty flag, provenance). Raises if any is
    missing, not finished, or a legacy row without artifacts."""
    from engine.common import tracking as xlog

    idx = xlog.load_index(None if runs_dir is None else __import__("pathlib").Path(runs_dir)
                          / "index.csv").set_index("run_id")
    missing = sorted(set(run_ids) - set(idx.index))
    if missing:
        raise LookupError(f"not in the registry: {missing[:5]}")
    rows = idx.loc[sorted(run_ids), ["name", "question", "status", "git_sha", "git_dirty",
                                     "provenance"]]
    bad = rows[(rows["status"] != "finished") | rows["provenance"].notna()]
    if len(bad):
        raise ValueError(f"{len(bad)} source run(s) are not plain finished runs:\n{bad}")
    return rows


def qas_seed_table(run):
    """PipelineRun.summary() sorted by seed, with the seed as a column (one row per seed)."""
    return run.summary().sort_values("seed").drop_duplicates("seed").reset_index(drop=True)



# ======================================================================
# thesis figures (notebook 03)
# ======================================================================
def _legend_top(fig, handles, ncol=None):
    """The one compact legend of a figure, above the panels."""
    fig.legend(handles=handles, loc="outside upper center", ncol=ncol or len(handles),
               handlelength=1.6, handletextpad=0.4, columnspacing=1.2, borderaxespad=0.1)


# ----------------------------------------------------------------------
# overview: one row per model, a box (or a single marker) per register
# ----------------------------------------------------------------------
def fig_overview_boxes(rows, xlabel, xlim=AUC_LIM, vlines=(), width=FULL_WIDTH, row_height=0.34):
    """rows: list of dict(label, family, values={n_qubits: values}) top to bottom, with
    dict(section=...) rows marking a group boundary (a thin line; the group names go in the
    caption). Each row holds the 8-qubit box above the 6-qubit one; a register with a single
    run is one marker. vlines: x positions of dotted reference lines."""
    offsets = {8: -0.2, 6: 0.2}
    pos, y, seps = [], 0.0, []
    for i, row in enumerate(rows):
        if "section" in row:
            if pos:
                seps.append(y - 0.5 + 0.15)
                y += 0.3
            pos.append(None)
        else:
            pos.append(y)
            y += 1.0
    n = sum(p is not None for p in pos)
    fig, ax = plt.subplots(figsize=(width, row_height * (n + 0.3 * len(seps)) + 1.0))
    rng = np.random.default_rng(0)
    for row, yrow in zip(rows, pos):
        if yrow is None:
            continue
        for reg, off in offsets.items():
            v = row["values"].get(reg)
            if v is None or len(np.atleast_1d(v)) == 0:
                continue
            _box(ax, yrow + off, np.atleast_1d(v), row["family"], reg, width=0.32, horizontal=True,
                 rng=rng)
    for s in seps:
        ax.axhline(s, color=INK_3, lw=0.6)
    for x in vlines:
        ax.axvline(x, color=INK_3, lw=0.9, ls=(0, (1.5, 2)), zorder=1)
    ax.set_yticks([p for p in pos if p is not None])
    ax.set_yticklabels([r["label"] for r, p in zip(rows, pos) if p is not None])
    ax.set_ylim(y - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    _check_inside([v for r in rows if "values" in r for v in r["values"].values()], xlim, "overview")
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    _legend_top(fig, [_register_handle(8), _register_handle(6)])
    return fig


# ----------------------------------------------------------------------
# box panels: groups along x, one box per side in each group
# ----------------------------------------------------------------------
def fig_box_panels(panels, sides, ylabel, ylim=AUC_LIM, ncols=None, width=FULL_WIDTH, height=2.3,
                   legend=True, xlabel=None):
    """panels: list of dict(groups=[dict(label, n_qubits, values={side key: values})],
    ref=None or y of a dashed reference line, band=None or (lo, hi) shaded, sides=None to
    override). sides: list of dict(key, label, family), drawn left to right in each group.
    A group with label None puts the side labels on the x axis instead (then no legend is
    needed). Shared y axis (ylim=None: common automatic range); letters when > 1 panel."""
    n = len(panels)
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))
    fig, grid = plt.subplots(nrows, ncols, figsize=(width, height * nrows), sharey=True,
                             squeeze=False)
    axes = list(grid.flat)
    for ax in axes[n:]:
        ax.set_visible(False)
    rng = np.random.default_rng(0)
    used = {}
    for ax, p in zip(axes, panels):
        ps = p.get("sides") or sides
        k = len(ps)
        single = all(g.get("label") is None for g in p["groups"])
        step = (0.5 if single else 0.36) if k > 1 else 0
        bw = (0.26 if single else 0.3) if k > 1 else 0.42
        ticks, labels = [], []
        for i, g in enumerate(p["groups"]):
            for j, s in enumerate(ps):
                if s["key"] not in g["values"]:
                    continue
                x = i + (j - (k - 1) / 2) * step
                _box(ax, x, g["values"][s["key"]], s["family"], g.get("n_qubits", 8), width=bw,
                     rng=rng)
                used.setdefault(s["label"], s["family"])
                if g.get("label") is None:
                    ticks.append(x)
                    labels.append(s["label"])
            if g.get("label") is not None:
                ticks.append(i)
                labels.append(g["label"])
        if p.get("band") is not None:
            ax.axhspan(*p["band"], color=BAND, alpha=0.5, lw=0, zorder=0)
        if p.get("ref") is not None:
            ax.axhline(p["ref"], color=INK_3, lw=1, ls=REF_LS, zorder=1)
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.5, len(p["groups"]) - 0.5)
        if xlabel:
            ax.set_xlabel(xlabel)
    for row in grid:
        row[0].set_ylabel(ylabel)
    if ylim is not None:
        _check_inside([v for p in panels for g in p["groups"] for v in g["values"].values()], ylim, "box panels")
        axes[0].set_ylim(*ylim)
    if n > 1:
        regs = [{g.get("n_qubits", 8) for g in p["groups"]} for p in panels]
        panel_letters(axes[:n], registers=[r.pop() for r in regs] if all(len(r) == 1 for r in regs) else None)
    if legend and len(used) > 1:
        _legend_top(fig, [_family_patch(f, lab) for lab, f in used.items()])
    return fig


# ----------------------------------------------------------------------
# training dynamics of the QSVDD: median and interquartile band over seeds
# ----------------------------------------------------------------------
def fig_training_dynamics(histories, family="qsvdd", width=FULL_WIDTH, height=3.6, smooth=10):
    """histories: {n_qubits: [history DataFrame (step, loss, val_auc) per seed]}. Columns =
    registers; top row: SVDD cost (running median over `smooth` steps, log scale), bottom row:
    validation AUC. Line = median over seeds, band = 1st-3rd quartile; no per-seed lines and no
    early-stopping marker (the reported model is the last step)."""
    import pandas as pd
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    pt = _pt()
    color = FAMILY_COLORS[family]
    regs = list(histories)
    fig, grid = plt.subplots(2, len(regs), figsize=(width, height), sharex=True, sharey="row",
                             squeeze=False, gridspec_kw=dict(height_ratios=[1, 1.15]))

    def _sci(v, _):
        m, e = f"{v:.0e}".split("e")
        return rf"${m}\times10^{{{int(e)}}}$" if m != "1" else rf"$10^{{{int(e)}}}$"

    for c, reg in enumerate(regs):
        losses, vals = [], []
        for h in histories[reg]:
            lh = h.dropna(subset=["loss"]).set_index("step")["loss"]
            losses.append(lh.rolling(smooth, min_periods=1, center=True).median())
            vals.append(h.dropna(subset=["val_auc"]).set_index("step")["val_auc"])
        for ax, frame in ((grid[0, c], pd.concat(losses, axis=1)), (grid[1, c], pd.concat(vals, axis=1))):
            q1, med, q3 = (frame.quantile(q, axis=1) for q in (0.25, 0.5, 0.75))
            ax.fill_between(frame.index, q1, q3, color=color, alpha=0.22, lw=0)
            ax.plot(frame.index, med, color=color, lw=1.5)
        grid[0, c].set_yscale("log")
        grid[0, c].yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        grid[0, c].yaxis.set_major_formatter(FuncFormatter(_sci))
        grid[0, c].yaxis.set_minor_formatter(NullFormatter())
        grid[1, c].set_xlabel("Passo de treino" if pt else "Training step")
    grid[1, 0].set_ylim(*AUC_LIM)
    grid[0, 0].set_ylabel("Custo SVDD" if pt else "SVDD cost")
    grid[1, 0].set_ylabel("AUC de validação" if pt else "Validation AUC")
    fig.align_ylabels(grid[:, 0])
    panel_letters(list(grid.flat), registers=regs * 2)
    return fig


# ----------------------------------------------------------------------
# QSVDD sensitivity sweeps (single run per point), 8q and 6q overlaid
# ----------------------------------------------------------------------
def _seed_band(ax, values, n_qubits):
    v = np.asarray(values, float)
    m, sd = v.mean(), v.std(ddof=1)
    ax.axhspan(m - sd, m + sd, color=BAND, alpha=0.45, lw=0, zorder=0)
    ax.axhline(m, color=INK_3, lw=0.8, ls="-" if n_qubits == 8 else (0, (3, 2)), zorder=1)


def fig_sensitivity(sweeps, refs=None, bands=None, width=FULL_WIDTH, height=2.5, ylim=AUC_LIM):
    """sweeps: {n_qubits: dict(q2=df, q3=df, ...)} as engine.qsvdd.load returns them; panels
    (a) latent dimension, (b) training size (log); the depolarizing-noise sweep (q4) is not drawn,
    since the thesis does not report it. Single runs as markers
    joined by a thin line. refs: optional {n_qubits: (n_train, values)} drawn on (b) as mean
    and 95 % CI, nudged right of n_train. bands: optional {n_qubits: per-seed AUCs of the
    reference configuration}, drawn on every panel as mean ± sd."""
    pt = _pt()
    spec = (("q2", "latent_dim", "Dimensão latente d" if pt else "Latent dimension d"),
            ("q3", "n_train", "Imagens de treino" if pt else "Training images"))
    fig, axes = plt.subplots(1, len(spec), figsize=(width, height), sharey=True)
    color = FAMILY_COLORS["qsvdd"]
    for ax, (key, xcol, xlabel) in zip(axes, spec):
        for reg, vals in (bands or {}).items():
            _seed_band(ax, vals, reg)
        for reg, d in sweeps.items():
            df = d[key].sort_values(xcol)
            ax.plot(df[xcol], df["test_auc"], color=color, lw=0.9, alpha=0.6,
                    ls="-" if reg == 8 else (0, (3, 2)), zorder=2)
            ax.scatter(df[xcol], df["test_auc"], **_marker_kw(reg, color, 18))
        ax.set_xlabel(xlabel)
    axes[0].set_xticks(sorted({int(v) for d in sweeps.values() for v in d["q2"]["latent_dim"]}))
    axes[1].set_xscale("log")
    c = FAMILY_COLORS["qas"]
    for i, (reg, (n, vals)) in enumerate((refs or {}).items()):
        m, lo, hi = mean_ci(vals)
        xn = n * (1.15 + 0.15 * i)
        axes[1].plot([xn, xn], [lo, hi], color=c, lw=1.6, zorder=3)
        axes[1].scatter([xn], [m], **_marker_kw(reg, c, 20))
    axes[0].set_ylabel(_t("auc"))
    _check_inside([d[k]["test_auc"] for d in sweeps.values() for k in ("q2", "q3")]
                  + [v for _, v in (refs or {}).values()], ylim, "sensitivity")
    axes[0].set_ylim(*ylim)
    panel_letters(axes)
    handles = [plt.Line2D([], [], color=color, lw=0.9, ls="-" if r == 8 else (0, (3, 2)),
                          marker=REGISTERS[r]["marker"], markersize=4,
                          markerfacecolor=color if REGISTERS[r]["filled"] else "white",
                          markeredgecolor=color, label=f"QSVDD, {r} qubits") for r in sweeps]
    if refs:
        handles.append(plt.Line2D([], [], color=c, lw=1.6, marker="o", markersize=4, label="QAS-TPE"))
    if bands:
        handles.append(Patch(facecolor=BAND, alpha=0.45, edgecolor="none",
                             label="referência ± dp" if pt else "reference ± sd"))
    _legend_top(fig, handles)
    return fig


# ----------------------------------------------------------------------
# ROC: mean curve with the seed band, one panel per register
# ----------------------------------------------------------------------
def seed_tpr(y, scores, fpr_points):
    """TPR of one seed at the given FPRs: linear interpolation of its ROC curve (sklearn's
    roc_curve, default drop_intermediate) with np.interp, the interpolation roc_mean averages."""
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y, scores)
    return np.interp(np.asarray(fpr_points, float), fpr, tpr)


def tpr_at_fpr(curves, fpr_points):
    """(seeds x points) array of seed_tpr over [(y, scores), ...]. For FPRs on the grid of roc_mean
    (multiples of 0.005, > 0) its column means are the mean curve of fig_roc_panels."""
    return np.array([seed_tpr(y, s, fpr_points) for y, s in curves])


def roc_mean(curves, grid=None):
    """(grid, mean TPR, 2.5 % TPR, 97.5 % TPR, per-seed AUCs) of [(y, scores), ...]: vertical
    averaging of the seed ROC curves on a common FPR grid."""
    from sklearn.metrics import roc_auc_score

    grid = np.linspace(0, 1, 201) if grid is None else grid
    tprs, aucs = [], []
    for y, s in curves:
        t = seed_tpr(y, s, grid)
        t[0] = 0.0
        tprs.append(t)
        aucs.append(roc_auc_score(y, s))
    tprs = np.array(tprs)
    lo, hi = np.percentile(tprs, [2.5, 97.5], axis=0)
    return grid, tprs.mean(axis=0), lo, hi, np.array(aucs)


def fig_roc_panels(panels, width=FULL_WIDTH):
    """panels: {n_qubits: [dict(label, family, curves=[(y, scores), ...])]}. Per model the
    vertically averaged ROC over seeds and the band of the 2.5-97.5 % seed percentiles; the
    chance diagonal dashed."""
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(width, width / n * 0.92 + 0.3), sharey=True,
                             squeeze=False)
    axes = axes[0]
    handles = {}
    for ax, (reg, models) in zip(axes, panels.items()):
        for m in models:
            color = FAMILY_COLORS[m["family"]]
            g, mean, lo, hi, _ = roc_mean(m["curves"])
            ax.fill_between(g, lo, hi, color=color, alpha=0.15, lw=0)
            ax.plot(g, mean, color=color, lw=1.6)
            handles.setdefault(m["label"], plt.Line2D([], [], color=color, lw=1.6, label=m["label"]))
        ax.plot([0, 1], [0, 1], color=INK_3, ls=REF_LS, lw=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        _no_grid(ax)
        ax.tick_params(direction="in")
        ax.set_xlabel(_t("fpr"))
    axes[0].set_ylabel(_t("tpr"))
    panel_letters(axes, registers=list(panels))
    _legend_top(fig, list(handles.values()))
    return fig


# ----------------------------------------------------------------------
# data: overlap with |+>^n per test class (colour = class, never a family colour)
# ----------------------------------------------------------------------
def plus_overlap_view(ov):
    """(lo, n_out): the lower end of the plotted range (1 % tail clipped) and how many images
    fall below it."""
    lo = np.floor(np.quantile(ov, 0.01) * 50) / 50
    return float(lo), int((np.asarray(ov) < lo).sum())


def fig_plus_overlap(panels, width=FULL_WIDTH, height=2.2):
    """|<+...+|x>|^2 per test class: panels {n_qubits: (overlap, y_anomaly)}, one histogram per
    class (density, shared bins), 1 % lower tail out of view (plus_overlap_view)."""
    pt = _pt()
    fig, axes = plt.subplots(1, len(panels), figsize=(width, height), squeeze=False)
    axes = axes[0]
    for ax, (reg, (ov, y)) in zip(axes, panels.items()):
        lo, _ = plus_overlap_view(ov)
        bins = np.linspace(lo, 1, 40)
        for cls, key in ((0, "target"), (1, "anomaly")):
            c = CLASS_COLORS[key]
            v = ov[y == cls]
            ax.hist(v, bins=bins, density=True, histtype="stepfilled", alpha=0.3, color=c)
            ax.hist(v, bins=bins, density=True, histtype="step", lw=1.2, color=c, ls=CLASS_LS[key])
        ax.set_xlabel("Sobreposição com o estado uniforme" if pt else "Overlap with the uniform state")
        ax.set_xlim(lo, 1)
    axes[0].set_ylabel("Densidade" if pt else "Density")
    panel_letters(axes, registers=list(panels))
    _legend_top(fig, [plt.Line2D([], [], color=CLASS_COLORS[k], ls=CLASS_LS[k], lw=1.2,
                                 label=xfig.CLASS_LABELS[k][xfig.LANG]) for k in ("target", "anomaly")])
    return fig


# ----------------------------------------------------------------------
# circuits: the winning QAS architectures as one matrix
# ----------------------------------------------------------------------
def arch_rotations(arch, n_qubits, gate_set="rxry"):
    """[[rotation name per qubit] per layer] of an architecture string such as "37-200"."""
    from engine.qas.search_space import build_space

    space = build_space(n_qubits, gate_set)
    return [list(space[int(b)][0]) for b in arch.split("-")]


def ry_share(archs, n_qubits, gate_set="rxry"):
    """Fraction of the (layer, qubit) slots of a list of architectures that hold an RY."""
    rots = [g for a in archs for layer in arch_rotations(a, n_qubits, gate_set) for g in layer]
    return float(np.mean([g == "ry" for g in rots]))


def _mpl_drawer(n_layers, rows, width, hidden=()):
    """PennyLane's MPLDrawer on a new figure of the given width, with equal aspect (so its gate boxes,
    circles and text keep their shape). rows: row keys top to bottom (the drawer's wire labels);
    hidden: rows whose full-width wire line is not drawn (label rows, or wires drawn as segments)."""
    from pennylane.drawer import MPLDrawer

    height = width * (len(rows) + 1) / (n_layers + 3)          # the drawer's xlim and ylim spans
    fig = plt.figure(figsize=(width, height), layout="none")
    opts = {"color": INK, "linewidth": 0.8, **{k: {"visible": False} for k in hidden}}
    drawer = MPLDrawer(n_layers, {k: i for i, k in enumerate(rows)}, wire_options=opts,
                       figsize=(width, height), fig=fig)
    drawer.fontsize = FONT_PT
    return drawer


_BOX = dict(facecolor="white", edgecolor=INK, linewidth=0.8)
_BOX_DARK = dict(facecolor=INK_2, edgecolor=INK, linewidth=0.8)


def _panel_letter(drawer, x, row, k, n_qubits):
    drawer.ax.text(x, row, f"({chr(97 + k)}) {register_tag(n_qubits)}", ha="left", va="center",
                   fontsize=LETTER_PT, fontweight="bold")


def fig_arch_layers(groups, width=FULL_WIDTH):
    """groups: list of dict(n_qubits, archs, seeds, gate_set="rxry"), stacked as panels (a), (b), ...
    Drawn with PennyLane's circuit drawer: in each panel one block per seed (labelled below), one
    column per layer, each wire's rotation as a gate box (RY dark with "Y", RX light with "X"). The
    CNOT ring after each layer is fixed and left out (it is in the circuit diagram of the QAS)."""
    rots = [[arch_rotations(a, g["n_qubits"], g.get("gate_set", "rxry")) for a in g["archs"]] for g in groups]
    block = max(len(r[0]) for r in rots) + 1                     # layers + a gap, the same in every panel
    n_cols = max(len(g["archs"]) for g in groups) * block
    rows, hidden = [], []
    for k, g in enumerate(groups):
        rows += [("letter", k)] + [(k, q) for q in range(g["n_qubits"])] + [("seed", k)]
        hidden += [("letter", k), ("seed", k)]
    d = _mpl_drawer(n_cols - 1, rows, width, hidden=rows)       # wires drawn per seed block below
    d.label([f"q{r[1]}" if r[0] not in ("letter", "seed") else "" for r in rows])
    for k, (g, rr) in enumerate(zip(groups, rots)):
        _panel_letter(d, -2.0, rows.index(("letter", k)), k, g["n_qubits"])
        for i, (seed, layers) in enumerate(zip(g["seeds"], rr)):
            x0 = i * block + (block - 1 - len(layers)) / 2       # centre the seed's columns in its block
            for q in range(g["n_qubits"]):
                d.ax.plot([x0 - 0.55, x0 + len(layers) - 0.45], [rows.index((k, q))] * 2, color=INK, lw=0.8,
                          zorder=1)
            for li, layer in enumerate(layers):
                for q, r in enumerate(layer):
                    dark = r == "ry"
                    d.box_gate(x0 + li, rows.index((k, q)), r[1].upper(), box_options=_BOX_DARK if dark else _BOX,
                               text_options=dict(color="white" if dark else INK, fontsize=FONT_PT - 1),
                               autosize=False)
            d.ax.text(x0 + (len(layers) - 1) / 2, rows.index(("seed", k)) - 0.2, f"s{seed}",
                      ha="center", va="center", fontsize=FONT_PT - 1)
    return d.fig


# ----------------------------------------------------------------------
# circuit diagrams: only the distinct layers of each ansatz, with their repetition count
# ----------------------------------------------------------------------
def qcnn_layer_groups(n_qubits):
    """The QSVDD QCNN as distinct layers: [dict(name, repeat, ops)] from
    engine.qsvdd.circuit.LAYOUTS, consecutive layers with the same wire pairs merged (8 qubits:
    A x2 ring, B x2 subset, C x1 readout pair). ops: one SU(4) block per pair, in gate order."""
    from engine.qsvdd.circuit import LAYOUTS

    groups = []
    for pairs in LAYOUTS[n_qubits]["layers"]:
        if groups and groups[-1]["pairs"] == list(pairs):
            groups[-1]["repeat"] += 1
        else:
            groups.append(dict(pairs=list(pairs), repeat=1))
    return [dict(name=chr(65 + i), repeat=g["repeat"],
                 ops=[dict(kind="block", wires=tuple(p), label="V") for p in g["pairs"]])
            for i, g in enumerate(groups)]


def qas_layer_groups(n_qubits, n_layers):
    """The QAS ansatz as one distinct layer (a rotation R in {RX, RY} on every wire, then the
    fixed CNOT ring of engine.qas.search_space.ring_cnots) repeated n_layers times."""
    from engine.qas.search_space import ring_cnots

    ops = [dict(kind="rot", wires=(q,), label="R") for q in range(n_qubits)]
    ops += [dict(kind="cnot", wires=tuple(c)) for c in ring_cnots(n_qubits)]
    return [dict(name="A", repeat=int(n_layers), ops=ops)]


def qas_arch_layer_groups(arch, n_qubits, gate_set="rxry"):
    """One searched architecture ("37-200") as distinct layers: in each layer the rotation the search
    chose on every wire (RX, or RY drawn dark), then the fixed CNOT ring; consecutive identical
    layers merge into "×k". Names A, B, ... in order."""
    from engine.qas.search_space import ring_cnots

    groups = []
    for rots in arch_rotations(arch, n_qubits, gate_set):
        if groups and groups[-1]["rots"] == rots:
            groups[-1]["repeat"] += 1
        else:
            groups.append(dict(rots=rots, repeat=1))
    return [dict(name=chr(65 + i), repeat=g["repeat"],
                 ops=[dict(kind="rot", wires=(q,), label=r.upper(), dark=r == "ry") for q, r in enumerate(g["rots"])]
                 + [dict(kind="cnot", wires=tuple(c)) for c in ring_cnots(n_qubits)])
            for i, g in enumerate(groups)]


def _pack_columns(ops, n_qubits):
    """Column of each op: after every earlier op on any wire its vertical span covers, so the
    gate order is kept and no two ops in a column overlap."""
    last = [-1] * n_qubits
    cols = []
    for op in ops:
        lo, hi = min(op["wires"]), max(op["wires"])
        c = max(last[lo:hi + 1]) + 1
        for w in range(lo, hi + 1):
            last[w] = c
        cols.append(c)
    return cols


CIRCUIT_COLS = 23.5     # drawer columns of every circuit figure: one scale (box and text size) for both


def _circuit_cols(panels, gap=0.6):
    """Natural width of fig_circuit_layers' panels, in drawer columns."""
    n = 0.0
    for p in panels:
        n += 1 + gap + sum(max(_pack_columns(l["ops"], p["n_qubits"])) + 1 + gap for l in p["layers"]) + 2.5
    return n - 2.5


def _cols_for(width):
    """Drawer columns that give a figure of this width the scale of the 16 cm circuit figures."""
    return width * (CIRCUIT_COLS + 3) / FULL_WIDTH - 3


def _one_circuit(panel):
    """A single circuit: half width when it fits there at (nearly) the common scale (at most 10 %
    smaller), else full width at the common scale, centred."""
    natural = _circuit_cols([panel])
    if natural + 3 <= 1.1 * (_cols_for(HALF_WIDTH) + 3):
        return fig_circuit_layers([panel], width=HALF_WIDTH, min_cols=_cols_for(HALF_WIDTH))
    return fig_circuit_layers([panel], width=FULL_WIDTH, min_cols=_cols_for(FULL_WIDTH), center=True)


@thesis_figure
def fig_qcnn(n_qubits=8):
    """The QSVDD QCNN of one register, drawn as in the thesis (distinct layers, repetition count)."""
    from engine.qsvdd.circuit import LAYOUTS

    return _one_circuit(dict(n_qubits=n_qubits, layers=qcnn_layer_groups(n_qubits),
                             readout=LAYOUTS[n_qubits]["readout"]))


@thesis_figure
def fig_qas_architecture(arch, n_qubits=8, gate_set="rxry"):
    """One searched architecture drawn as in the thesis: its distinct layers (the rotation chosen on
    every wire, RY dark, and the CNOT ring), the repetition count, readout on every wire."""
    return _one_circuit(dict(n_qubits=n_qubits, layers=qas_arch_layer_groups(arch, n_qubits, gate_set),
                             readout=range(n_qubits)))


def fig_circuit_layers(panels, width=FULL_WIDTH, embed_label="S(x)", min_cols=CIRCUIT_COLS, center=False):
    """panels: list of dict(n_qubits, layers=[dict(name, repeat, ops)] (qcnn_layer_groups /
    qas_layer_groups), readout=wires measured), side by side as (a), (b), ... Drawn with PennyLane's
    circuit drawer (box_gate, CNOT, measure, erase_wire): the amplitude embedding, each distinct
    layer once on a light background with its name and repetition below ("A ×2"), and the
    measurement on the readout wires. A two-qubit block on non-neighbouring wires is two boxes joined
    by a line; a wire stops after its last gate unless it is read out. A narrow circuit is spread over
    min_cols columns (each panel at the start of its share), so every circuit figure has one scale."""
    gap = 0.6
    layouts, x = [], 0.0
    for p in panels:
        start = x
        embed_x = x
        x += 1 + gap
        spans = []
        for layer in p["layers"]:
            cols = _pack_columns(layer["ops"], p["n_qubits"])
            spans.append((x, cols))
            x += max(cols) + 1 + gap
        meas_x = x
        layouts.append((start, embed_x, spans, meas_x))
        x = meas_x + 2.5                                       # room for the next panel's wire labels
    n_cols = x - 2.5
    if n_cols < min_cols:                                      # same scale as the widest circuit figure
        slot = (min_cols + 2.5) / len(panels)
        shift = (min_cols - n_cols) / 2 if center and len(panels) == 1 else 0.0
        layouts = [(start + k * slot - start + shift, embed_x + k * slot - start + shift,
                    [(x0 + k * slot - start + shift, cols) for x0, cols in spans], meas_x + k * slot - start + shift)
                   for k, (start, embed_x, spans, meas_x) in enumerate(layouts)]
        n_cols = min_cols
    max_q = max(p["n_qubits"] for p in panels)
    rows = [("letter",)] + list(range(max_q)) + [("name",)]
    d = _mpl_drawer(n_cols, rows, width, hidden=rows)           # wires drawn per panel below
    ax = d.ax
    if layouts[0][0] < 0.5:                                    # first panel at the left edge: drawer labels
        d.label([""] + [f"q{q}" for q in range(max_q)] + [""])
    for k, (p, (start, embed_x, spans, meas_x)) in enumerate(zip(panels, layouts)):
        nq = p["n_qubits"]
        readout = set(p["readout"])
        if len(panels) > 1:
            _panel_letter(d, start - 1.6 if k else -2.0, 0, k, nq)
        if k or start >= 0.5:                                   # this panel's own wire labels
            for q in range(nq):
                ax.text(start - 0.9, rows.index(q), f"q{q}", ha="center", va="center", fontsize=FONT_PT)
        y = rows.index                                          # the drawer places gates at row positions
        d.box_gate(embed_x, [y(0), y(nq - 1)], embed_label, box_options=_BOX, active_wire_notches=False,
                   text_options=dict(rotation=90, fontsize=FONT_PT), autosize=False)
        last = {q: embed_x for q in range(nq)}
        for layer, (x0, cols) in zip(p["layers"], spans):
            x1 = x0 + max(cols)
            ax.add_patch(plt.Rectangle((x0 - 0.45, rows.index(0) - 0.5), x1 - x0 + 0.9, nq,
                                       color=BAND, alpha=0.4, lw=0, zorder=0))
            for op, c in zip(layer["ops"], cols):
                xc = x0 + c
                ws = op["wires"]
                for w in ws:
                    last[w] = max(last[w], xc)
                if op["kind"] == "cnot":
                    d.CNOT(xc, [y(w) for w in ws], options=dict(color=INK, linewidth=0.8))
                elif op["kind"] == "rot" or abs(ws[0] - ws[1]) == 1:
                    dark = op.get("dark", False)
                    d.box_gate(xc, [y(w) for w in ws], op["label"], box_options=_BOX_DARK if dark else _BOX,
                               active_wire_notches=False,
                               text_options=dict(fontsize=FONT_PT, color="white" if dark else INK,
                                                 style="normal" if len(op["label"]) > 1 else "italic"))
                else:                                           # block on non-neighbouring wires
                    ax.plot([xc, xc], [y(ws[0]), y(ws[1])], color=INK, lw=0.8, zorder=1.5)
                    for w in ws:
                        d.box_gate(xc, y(w), op["label"], box_options=_BOX,
                                   text_options=dict(fontsize=FONT_PT, style="italic"))
            ax.text((x0 + x1) / 2, rows.index(nq - 1) + 0.85, f"{layer['name']} ×{layer['repeat']}",
                    ha="center", va="center", fontsize=FONT_PT)
        for q in readout:
            d.measure(meas_x, y(q), box_options=dict(_BOX), lines_options=dict(color=INK, linewidth=0.8))
        # wires: from this panel's labels to the last gate, or to the measurement on a readout wire
        for q in range(nq):
            end = meas_x if q in readout else last[q]
            ax.plot([start - (1.0 if start < 0.5 else 0.5), end], [rows.index(q)] * 2, color=INK, lw=0.8, zorder=1)
    return d.fig
