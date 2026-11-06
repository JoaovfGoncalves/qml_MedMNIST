"""Side-by-side helpers for the QSVDD (fixed QCNN) and QAS (searched ansatz) pipelines.

Used by notebooks/03_comparacoes_figuras.ipynb. Labels follow engine.common.figures.LANG.

The second half of the module ("findings figures") is the house style of the thesis
comparison figures: colour = model family (FAMILY_COLORS), marker = register (REGISTERS: 8
qubits filled circle, 6 qubits open square), per-seed points always drawn next to the mean and
its 95 % bootstrap CI (mean_ci), sample sd with ddof=1, PNG at 300 dpi + vector PDF.
"""

import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
from sklearn.metrics import roc_auc_score, roc_curve

from engine.common import figures as xfig

_L = {
    "auc":       {"pt": "AUC de teste", "en": "Test AUC"},
    "cmp_t":     {"pt": "QSVDD × QAS: AUC de teste por semente", "en": "QSVDD vs. QAS: test AUC by seed"},
    "roc_t":     {"pt": "Curvas ROC no teste", "en": "Test ROC curves"},
    "fpr":       {"pt": "Taxa de falsos positivos", "en": "False positive rate"},
    "tpr":       {"pt": "Taxa de verdadeiros positivos", "en": "True positive rate"},
    "chance":    {"pt": "acaso", "en": "chance"},
    "res_t":     {"pt": "Recursos do circuito", "en": "Circuit resources"},
    "n_params":  {"pt": "parâmetros", "en": "parameters"},
    "cnots":     {"pt": "CNOTs", "en": "CNOTs"},
    "depth":     {"pt": "profundidade", "en": "depth"},
}


def _t(key):
    return _L[key][xfig.LANG]


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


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


# ----------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------
def fig_auc_by_seed(groups, refs=None, title=None):
    """Box + per-seed points for each group {label: [auc, ...]}; refs {label: auc} as lines."""
    labels = list(groups)
    fig, ax = plt.subplots(figsize=(max(6, 1.9 * len(labels)), 4.4))
    cmap = plt.get_cmap("tab10")
    ax.boxplot([groups[k] for k in labels], positions=range(len(labels)), widths=0.5,
               showfliers=False, medianprops=dict(color="black"))
    rng = np.random.default_rng(0)
    for i, k in enumerate(labels):
        v = np.asarray(groups[k], dtype=float)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=cmap(i % 10), zorder=3)
        ax.annotate(f"{v.mean():.3f} ± {v.std():.3f}\n(n={len(v)})", (i, v.max()),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
    styles = ["--", ":", "-.", (0, (5, 2, 1, 2))]
    for j, (label, value) in enumerate((refs or {}).items()):
        ax.axhline(value, color="0.45", lw=1, ls=styles[j % len(styles)], label=f"{label} ({value:.3f})")
    values = np.concatenate([np.asarray(v, dtype=float) for v in groups.values()]
                            + [np.asarray(list((refs or {}).values()), dtype=float)])
    lo, hi = values.min(), values.max()
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.18 * (hi - lo))  # room for the mean ± std labels
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(_t("auc"))
    ax.set_title(title or _t("cmp_t"))
    if refs:
        ax.legend(fontsize=7, frameon=False, loc="lower left")
    _clean(ax)
    fig.tight_layout()
    return fig


def fig_roc_overlay(curves, title=None):
    """curves {label: (y_true, scores)} or {label: [(y_true, scores), ...]} (thin lines)."""
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    cmap = plt.get_cmap("tab10")
    for i, (label, data) in enumerate(curves.items()):
        many = isinstance(data, list)
        for k, (y, s) in enumerate(data if many else [data]):
            fpr, tpr, _ = roc_curve(y, s)
            auc = roc_auc_score(y, s)
            ax.plot(fpr, tpr, color=cmap(i % 10), lw=1 if many else 2, alpha=0.6 if many else 1,
                    label=(f"{label} (AUC={auc:.3f})" if not many else
                           (f"{label} ({len(data)} sementes)" if xfig.LANG == "pt" else
                            f"{label} ({len(data)} seeds)") if k == 0 else None))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label=_t("chance"))
    ax.set_xlabel(_t("fpr"))
    ax.set_ylabel(_t("tpr"))
    ax.set_title(title or _t("roc_t"))
    ax.legend(fontsize=8, loc="lower right")
    _clean(ax)
    fig.tight_layout()
    return fig


def fig_resources(table):
    """Bars of parameters, CNOTs and depth per circuit (rows of a resources DataFrame)."""
    keys = ("n_params", "cnots", "depth")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    names = [f"{m}\n{a}" for m, a in zip(table["model"], table["arch"])]
    cmap = plt.get_cmap("tab10")
    colors = [cmap(0) if m.startswith("QSVDD") else cmap(1) for m in table["model"]]
    for ax, key in zip(axes, keys):
        ax.bar(range(len(table)), table[key], color=colors)
        ax.set_xticks(range(len(table)))
        ax.set_xticklabels(names, fontsize=7, rotation=45, ha="right")
        ax.set_title(_t(key))
        _clean(ax)
    fig.suptitle(_t("res_t"))
    fig.tight_layout()
    return fig


# ======================================================================
# findings figures (notebook 03): house style, loaders, provenance
# ======================================================================
#: Model family -> colour. First three slots of the reference categorical palette (validated
#: all-pairs for colour-vision deficiency in light mode); the classical baselines are a neutral.
FAMILY_COLORS = {
    "qsvdd": "#2a78d6",       # blue
    "qas": "#eb6834",         # orange (TPE search)
    "qas_random": "#1baf7a",  # aqua (random search)
    "classical": "#6f6e69",   # neutral gray
    "reference": "#6f6e69",   # controls (untrained circuit, supervised ceiling): same neutral
}
INK, INK_2, INK_3 = "#0b0b0b", "#52514e", "#a3a29c"

#: Register -> marker. Shape AND fill differ, so the two survive grayscale print.
REGISTERS = {
    8: dict(marker="o", filled=True, pt="8 qubits (pixels 16×16)", en="8 qubits (16×16 pixels)"),
    6: dict(marker="s", filled=False, pt="6 qubits (features 8×8)", en="6 qubits (8×8 features)"),
}
FULL_WIDTH, HALF_WIDTH = 6.3, 3.1     # inches, LaTeX \textwidth and half of it
DPI = xfig.DPI                         # 300


def use_thesis_style():
    """rcParams of the thesis figures (call once in the notebook)."""
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": INK_2,
        "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "lines.linewidth": 1.5, "savefig.dpi": DPI, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 110,
    })


def register_label(n_qubits):
    return REGISTERS[n_qubits][xfig.LANG]


def _marker_kw(n_qubits, color, size=36):
    r = REGISTERS[n_qubits]
    return dict(marker=r["marker"], s=size, color=color if r["filled"] else "white",
                edgecolors=color, linewidths=1.4, zorder=4)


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


# ----------------------------------------------------------------------
# generic forest / dot plot: rows x registers, per-seed points + mean and 95 % CI
# ----------------------------------------------------------------------
def fig_forest(rows, xlabel, ref=None, ref_label=None, title=None, value_fmt="{:.3f}",
               width=FULL_WIDTH, xlim=None, show_values=True):
    """rows: list of dict(label, family, values={n_qubits: [per-seed values]}) top to bottom;
    a dict(section="text") row draws a section header instead. One mark per register on each
    row (offset vertically), seeds as small points, the mean as the register marker with its
    95 % bootstrap CI. Single values (n = 1) are drawn as the marker alone. Right-hand column:
    the mean of each register.
    """
    regs = [8, 6]
    offsets = {8: -0.17, 6: 0.17}
    n = len(rows)
    fig, ax = plt.subplots(figsize=(width, max(0.36 * n + 1.3, 2.4)))
    rng = np.random.default_rng(0)
    ylabels = []
    for i, row in enumerate(rows):
        if "section" in row:
            ax.text(-0.01, i, row["section"], transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=8, fontweight="bold", color=INK)
            ax.axhline(i + 0.5, color=INK_3, lw=0.5)
            ylabels.append("")
            continue
        ylabels.append(row["label"])
        color = FAMILY_COLORS[row["family"]]
        texts = []
        for reg in regs:
            v = row["values"].get(reg)
            if v is None or len(np.atleast_1d(v)) == 0:
                texts.append("—")
                continue
            v = np.atleast_1d(np.asarray(v, dtype=float))
            y = i + offsets[reg]
            m, lo, hi = mean_ci(v)
            if len(v) > 1:
                ax.scatter(v, y + rng.uniform(-0.06, 0.06, len(v)), s=7, color=color, alpha=0.35,
                           linewidths=0, zorder=2)
                ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=3)
            ax.scatter([m], [y], **_marker_kw(reg, color, 34))
            texts.append(value_fmt.format(m) + ("" if len(v) > 1 else "*"))
        if show_values:
            ax.text(1.01, i, "   ".join(f"{t:>6}" for t in texts), transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=7.5, color=INK_2, family="monospace")
    if show_values:
        ax.text(1.01, 1.0, "   ".join(f"{h:>6}" for h in ("8q", "6q")), transform=ax.transAxes,
                ha="left", va="bottom", fontsize=7.5, color=INK, family="monospace",
                fontweight="bold")
    if ref is not None:
        ax.axvline(ref, color=INK_3, lw=1, ls="--", zorder=1)
        if ref_label:
            ax.text(ref, n - 0.4, f" {ref_label}", fontsize=7, color=INK_2, va="top")
    ax.set_yticks(range(n))
    ax.set_yticklabels(ylabels)
    ax.set_ylim(n - 0.5, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    if xlim:
        ax.set_xlim(*xlim)
    if title:
        ax.set_title(title, loc="left")
    handles = [plt.Line2D([], [], ls="", marker=REGISTERS[r]["marker"], markersize=6,
                          markerfacecolor=INK_2 if REGISTERS[r]["filled"] else "white",
                          markeredgecolor=INK_2, label=register_label(r)) for r in regs]
    note = ("média e IC95 % (bootstrap); pontos = sementes; * = 1 execução"
            if xfig.LANG == "pt" else "mean and 95 % CI (bootstrap); dots = seeds; * = single run")
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False,
              title=note, title_fontsize=7, alignment="left", borderaxespad=0.2,
              columnspacing=1.2, handletextpad=0.3)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# paired slopes: per-seed lines across stages, one panel per group
# ----------------------------------------------------------------------
def fig_slopes(panels, stages, ylabel=None, title=None, ref=None, ref_label=None,
               width=FULL_WIDTH, height=2.8):
    """panels: list of dict(title, family, n_qubits, df) with one column per stage key in
    `stages` ({key: tick label}) and one row per seed. Thin lines = seeds, thick = mean, with
    the per-stage 95 % CI as error bars. Shared y axis."""
    keys = list(stages)
    fig, axes = plt.subplots(1, len(panels), figsize=(width, height), sharey=True, squeeze=False)
    axes = axes[0]
    x = np.arange(len(keys))
    for ax, p in zip(axes, panels):
        color = FAMILY_COLORS[p["family"]]
        vals = p["df"][keys].to_numpy(dtype=float)
        for row in vals:
            ax.plot(x, row, color=color, alpha=0.25, lw=0.8, zorder=2)
        stats_ = [mean_ci(vals[:, j]) for j in range(len(keys))]
        means = [s[0] for s in stats_]
        ax.plot(x, means, color=color, lw=2.2, zorder=3)
        for j, (m, lo, hi) in enumerate(stats_):
            ax.plot([j, j], [lo, hi], color=color, lw=2, zorder=3, solid_capstyle="round")
            ax.scatter([j], [m], **_marker_kw(p["n_qubits"], color, 40))
            ax.annotate(f"{m:.3f}", (j, m), xytext=(6, 0), textcoords="offset points",
                        fontsize=7.5, color=INK_2, va="center")
        if ref is not None:
            ax.axhline(ref, color=INK_3, lw=1, ls="--", zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels([stages[k] for k in keys], fontsize=8)
        ax.set_xlim(-0.3, len(keys) - 0.4)
        ax.set_title(f"{p['title']}\n(n = {len(vals)})", fontsize=8)
    axes[0].set_ylabel(ylabel or _t("auc"))
    if ref is not None and ref_label:
        axes[-1].text(len(keys) - 0.45, ref, ref_label, fontsize=7, color=INK_2, ha="right",
                      va="bottom")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# validation vs test: selection optimism
# ----------------------------------------------------------------------
def fig_val_vs_test(groups, width=HALF_WIDTH * 1.35):
    """groups: list of dict(label, family, n_qubits, val, test). Seeds as points, the seed
    picked by the best validation AUC ringed, y = x dashed."""
    fig, ax = plt.subplots(figsize=(width, width))
    allv = []
    for g in groups:
        color = FAMILY_COLORS[g["family"]]
        val, test = np.asarray(g["val"], float), np.asarray(g["test"], float)
        allv += [*val, *test]
        gap = (val - test).mean()
        ax.scatter(val, test, label=f"{g['label']}: val − teste = {gap:+.3f}",
                   **_marker_kw(g["n_qubits"], color, 26))
        k = int(np.argmax(val))
        ax.scatter([val[k]], [test[k]], s=150, facecolors="none", edgecolors=color, lw=1.2,
                   zorder=5)
    lo, hi = min(allv) - 0.01, max(allv) + 0.01
    ax.plot([lo, hi], [lo, hi], color=INK_3, ls="--", lw=1, zorder=1)
    ax.text(hi, hi, " y = x", fontsize=7, color=INK_2, ha="right", va="bottom")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    pt = xfig.LANG == "pt"
    ax.set_xlabel("AUC de validação" if pt else "Validation AUC")
    ax.set_ylabel("AUC de teste" if pt else "Test AUC")
    ax.legend(fontsize=7, frameon=False, loc="upper left",
              title=("anel = semente escolhida pela validação" if pt else
                     "ring = seed picked by validation"), title_fontsize=7)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# QSVDD sensitivity sweeps (single seed per point), 8q and 6q overlaid
# ----------------------------------------------------------------------
def fig_sensitivity(sweeps, refs=None, width=FULL_WIDTH, height=2.5):
    """sweeps: {n_qubits: dict(q2=df, q3=df, q4=df)} as engine.qsvdd.load returns them.
    refs: optional {n_qubits: (n_train, values)} drawn on the Q3 panel (e.g. QAS at n = 200)."""
    pt = xfig.LANG == "pt"
    spec = (("q2", "latent_dim", xfig.t("x_latent_dim"), "Q2: dimensão latente" if pt else "Q2: latent dim"),
            ("q3", "n_train", "Nº de imagens de treino" if pt else "Training images",
             "Q3: tamanho do treino" if pt else "Q3: training size"),
            ("q4", "depol_p", "p de despolarização" if pt else "depolarizing p",
             "Q4: ruído (inferência)" if pt else "Q4: noise (inference)"))
    fig, axes = plt.subplots(1, 3, figsize=(width, height), sharey=True)
    color = FAMILY_COLORS["qsvdd"]
    for ax, (key, xcol, xlabel, title) in zip(axes, spec):
        for reg, d in sweeps.items():
            df = d[key].sort_values(xcol)
            ax.plot(df[xcol], df["test_auc"], color=color, lw=1, alpha=0.6,
                    ls="-" if reg == 8 else (0, (3, 2)), zorder=2)
            ax.scatter(df[xcol], df["test_auc"], **_marker_kw(reg, color, 28))
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
        ax.set_axisbelow(True)
    axes[1].set_xscale("log")
    for reg, (n, vals) in (refs or {}).items():
        m, lo, hi = mean_ci(vals)
        c = FAMILY_COLORS["qas"]
        axes[1].plot([n, n], [lo, hi], color=c, lw=2, zorder=3)
        axes[1].scatter([n], [m], **_marker_kw(reg, c, 30))
    if refs:
        axes[1].text(0.98, 0.04, "laranja: QAS (TPE), n = 200" if pt else "orange: QAS (TPE), n = 200",
                     transform=axes[1].transAxes, ha="right", fontsize=7, color=INK_2)
    axes[0].set_ylabel(_t("auc"))
    handles = [plt.Line2D([], [], color=color, ls="-" if r == 8 else (0, (3, 2)),
                          marker=REGISTERS[r]["marker"],
                          markerfacecolor=color if REGISTERS[r]["filled"] else "white",
                          markeredgecolor=color, label=register_label(r)) for r in sweeps]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.06),
               title="QSVDD, 1 semente por ponto" if pt else "QSVDD, one seed per point",
               title_fontsize=7.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def fig_qsvdd_vs_dsvdd(q5, width=FULL_WIDTH, height=2.5):
    """Q5: QSVDD and the classical DSVDD by latent_dim, one panel per register."""
    pt = xfig.LANG == "pt"
    fig, axes = plt.subplots(1, len(q5), figsize=(width, height), sharey=True, squeeze=False)
    for ax, (reg, df) in zip(axes[0], q5.items()):
        df = df.sort_values("latent_dim")
        for col, fam, lab in (("qsvdd_test_auc", "qsvdd", "QSVDD (75 parâmetros)" if pt else "QSVDD (75 params)"),
                              ("test_auc", "classical", "DSVDD clássico" if pt else "classical DSVDD")):
            c = FAMILY_COLORS[fam]
            ax.plot(df["latent_dim"], df[col], color=c, lw=1, alpha=0.7)
            ax.scatter(df["latent_dim"], df[col], label=lab, **_marker_kw(reg, c, 28))
        ax.set_title(register_label(reg), fontsize=8.5)
        ax.set_xlabel(xfig.t("x_latent_dim"))
        ax.set_xticks(df["latent_dim"])
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel(_t("auc"))
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles = [plt.Line2D([], [], ls="-", marker="o", color=FAMILY_COLORS[f]) for f in ("qsvdd", "classical")]
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06),
               title="1 execução por ponto; marcador = registro" if pt else
               "one run per point; marker = register", title_fontsize=7.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


# ----------------------------------------------------------------------
# paired differences (forest of deltas with CI), e.g. the Q6 centre ablation
# ----------------------------------------------------------------------
def fig_delta_forest(panels, rows, xlabel, width=FULL_WIDTH):
    """panels: {panel title: {row label: dict(delta, ci_lo, ci_hi, p_wilcoxon, n_qubits)}};
    rows: row labels top to bottom. Each panel has its own x axis with 0 marked."""
    fig, axes = plt.subplots(1, len(panels), figsize=(width, 0.42 * len(rows) + 1.1),
                             sharey=True, squeeze=False)
    axes = axes[0]
    color = FAMILY_COLORS["qsvdd"]
    for ax, (ptitle, d) in zip(axes, panels.items()):
        for i, lab in enumerate(rows):
            if lab not in d:
                continue
            r = d[lab]
            ax.plot([r["ci_lo"], r["ci_hi"]], [i, i], color=color, lw=2, solid_capstyle="round")
            ax.scatter([r["delta"]], [i], **_marker_kw(r["n_qubits"], color, 34))
            ax.annotate(f"p={r['p_wilcoxon']:.2g}", (r["ci_hi"], i), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=7, color=INK_2)
        ax.axvline(0, color=INK_3, lw=1, ls="--", zorder=1)
        ax.set_title(ptitle, fontsize=8.5)
        ax.set_xlabel(xlabel)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + 0.25 * (hi - lo))   # room for the p labels
        ax.grid(axis="x", color="#e4e3df", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels(rows)
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    for ax in axes:
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# ROC: every seed thin, the validation-selected seed bold; one panel per register
# ----------------------------------------------------------------------
def fig_roc_panels(panels, width=FULL_WIDTH):
    """panels: {n_qubits: [dict(label, family, curves=[(y, scores), ...], selected=index)]}."""
    pt = xfig.LANG == "pt"
    fig, axes = plt.subplots(1, len(panels), figsize=(width, width / len(panels) + 0.35),
                             squeeze=False)
    for ax, (reg, models) in zip(axes[0], panels.items()):
        for m in models:
            color = FAMILY_COLORS[m["family"]]
            for k, (y, s) in enumerate(m["curves"]):
                fpr, tpr, _ = roc_curve(y, s)
                if k == m["selected"]:
                    continue
                ax.plot(fpr, tpr, color=color, lw=0.6, alpha=0.3)
            y, s = m["curves"][m["selected"]]
            fpr, tpr, _ = roc_curve(y, s)
            aucs = [roc_auc_score(yy, ss) for yy, ss in m["curves"]]
            ax.plot(fpr, tpr, color=color, lw=2,
                    label=f"{m['label']}: {roc_auc_score(y, s):.3f} "
                          f"({'média' if pt else 'mean'} {np.mean(aucs):.3f}, n={len(aucs)})")
        ax.plot([0, 1], [0, 1], color=INK_3, ls="--", lw=1)
        ax.set_aspect("equal")
        ax.set_xlabel(_t("fpr"))
        ax.set_title(register_label(reg), fontsize=8.5)
        ax.legend(fontsize=6.5, frameon=False, loc="lower right",
                  title="AUC da semente escolhida pela validação" if pt else
                  "AUC of the validation-selected seed", title_fontsize=6.5)
    axes[0][0].set_ylabel(_t("tpr"))
    fig.tight_layout()
    return fig


def fig_plus_overlap(panels, width=FULL_WIDTH):
    """|<+...+|x>|^2 per test class: panels {n_qubits: (overlap, y_anomaly)}."""
    pt = xfig.LANG == "pt"
    fig, axes = plt.subplots(1, len(panels), figsize=(width, 2.4), squeeze=False)
    for ax, (reg, (ov, y)) in zip(axes[0], panels.items()):
        lo = np.floor(np.quantile(ov, 0.01) * 50) / 50       # 1 % tail clipped from the view
        bins = np.linspace(lo, 1, 40)
        for cls, key in ((0, "target"), (1, "anomaly")):
            c = xfig.COLORS["pneumonia" if cls == 0 else "normal"]
            v = ov[y == cls]
            ax.hist(v, bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=c)
            ax.hist(v, bins=bins, density=True, histtype="step", lw=1.2, color=c,
                    label=f"{xfig.CLASS_LABELS[key][xfig.LANG]}: {'média' if pt else 'mean'} {v.mean():.3f}")
        ax.set_title(register_label(reg), fontsize=8.5)
        ax.set_xlabel(rf"$|\langle +^{{\otimes {reg}}} | x \rangle|^2$")
        ax.set_xlim(lo, 1)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.4)          # headroom for the legend
        n_out = int((ov < lo).sum())
        ax.text(0.02, 0.70, f"{n_out} {'imagens <' if pt else 'images <'} {lo:.2f} {'fora da vista' if pt else 'not shown'}",
                transform=ax.transAxes, fontsize=6.5, color=INK_2)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    axes[0][0].set_ylabel("Densidade" if pt else "Density")
    fig.tight_layout()
    return fig
