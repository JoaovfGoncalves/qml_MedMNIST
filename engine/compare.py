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
#: Test-set class -> colour (data and score figures). Red / violet are slots 8 and 7 of the same
#: palette, so no class shares a colour with a model family (blue is QSVDD, not "normal").
#: OKLab dE between them >= 24 under protan / deutan / tritan simulation, 31 for normal vision.
CLASS_COLORS = {"target": "#e34948",    # pneumonia, the class every model trains on
                "anomaly": "#6250d6"}   # normal, the anomaly (y = 1)
CLASS_LS = {"target": "-", "anomaly": (0, (3, 1.5))}   # second encoding: survives grayscale print
INK, INK_2, INK_3 = "#0b0b0b", "#52514e", "#a3a29c"
GRID, BAND = "#e4e3df", "#d9d8d3"

#: Register -> marker. Shape AND fill differ, so the two survive grayscale print. A contrast
#: between the two registers (6q - 8q) gets its own open diamond.
REGISTERS = {
    8: dict(marker="o", filled=True, pt="8 qubits (pixels 16×16)", en="8 qubits (16×16 pixels)"),
    6: dict(marker="s", filled=False, pt="6 qubits (features 8×8)", en="6 qubits (8×8 features)"),
    None: dict(marker="D", filled=False, pt="6q − 8q", en="6q − 8q"),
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


def _pt():
    return xfig.LANG == "pt"


def _marker_kw(n_qubits, color, size=36):
    r = REGISTERS[n_qubits]
    return dict(marker=r["marker"], s=size, color=color if r["filled"] else "white",
                edgecolors=color, linewidths=1.4, zorder=4)


def _register_handle(n_qubits, color=INK_2, ls=""):
    r = REGISTERS[n_qubits]
    return plt.Line2D([], [], ls=ls, color=color, marker=r["marker"], markersize=6,
                      markerfacecolor=color if r["filled"] else "white", markeredgecolor=color,
                      label=register_label(n_qubits))


def _xgrid(ax):
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _ygrid(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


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


# ----------------------------------------------------------------------
# rows with section headers (forest and contrast plots share the layout)
# ----------------------------------------------------------------------
def _row_positions(rows):
    """y of every row; a section header takes 0.75 of a row plus a 0.25 gap before it."""
    pos, y = [], 0.0
    for i, row in enumerate(rows):
        if "section" in row:
            y += 0.25 if i else 0.0
            pos.append(y)
            y += 0.75
        else:
            pos.append(y)
            y += 1.0
    return pos, y


def _draw_sections(ax, rows, pos):
    for i, (row, y) in enumerate(zip(rows, pos)):
        if "section" not in row:
            continue
        ax.text(-0.01, y, row["section"], transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=7.5, fontweight="bold", color=INK_2)
        if i:
            ax.axhline(y - 0.55, color=INK_3, lw=0.5)


def _finish_rows(ax, rows, pos, span):
    ax.set_yticks([y for row, y in zip(rows, pos) if "section" not in row])
    ax.set_yticklabels([row["label"] for row in rows if "section" not in row])
    ax.set_ylim(span - 0.5, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


# ----------------------------------------------------------------------
# forest / dot plot: rows x registers, per-seed points + mean and 95 % CI
# ----------------------------------------------------------------------
def fig_forest(rows, xlabel, ref=None, ref_label=None, title=None, value_fmt="{:.3f}",
               width=FULL_WIDTH, xlim=None, show_values=True, single_ci=None, vlines=(),
               band=None):
    """rows: list of dict(label, family, values={n_qubits: [per-seed values]}) top to bottom;
    a dict(section="text") row draws a compact section header instead. One mark per register on
    each row (offset vertically), seeds as small points, the mean as the register marker with
    its 95 % bootstrap CI. Right-hand column: the mean of each register.

    single_ci: callable value -> (lo, hi), drawn as a thin light whisker on single values (n = 1),
        e.g. auc_ci_hanley: the test-set interval that single runs have no seeds to show.
    vlines: [(x, label)] dotted reference lines, labelled at the top.
    band: (lo, hi, label) shaded vertical band behind the data.
    """
    regs = [8, 6]
    offsets = {8: -0.17, 6: 0.17}
    pos, span = _row_positions(rows)
    fig, ax = plt.subplots(figsize=(width, max(0.34 * span + 1.4, 2.4)))
    rng = np.random.default_rng(0)
    if band is not None:
        ax.axvspan(band[0], band[1], color=BAND, alpha=0.45, lw=0, zorder=0)
        ax.text((band[0] + band[1]) / 2, -0.58, band[2], ha="center", va="top",
                fontsize=6.5, color=INK_2)
    _draw_sections(ax, rows, pos)
    for row, yrow in zip(rows, pos):
        if "section" in row:
            continue
        color = FAMILY_COLORS[row["family"]]
        texts = []
        for reg in regs:
            v = row["values"].get(reg)
            if v is None or len(np.atleast_1d(v)) == 0:
                texts.append("—")
                continue
            v = np.atleast_1d(np.asarray(v, dtype=float))
            y = yrow + offsets[reg]
            m, lo, hi = mean_ci(v)
            if len(v) > 1:
                ax.scatter(v, y + rng.uniform(-0.06, 0.06, len(v)), s=7, color=color, alpha=0.35,
                           linewidths=0, zorder=2)
                ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=3)
            elif single_ci is not None:
                slo, shi = single_ci(m)
                ax.plot([slo, shi], [y, y], color=color, lw=0.9, alpha=0.55, zorder=3)
            ax.scatter([m], [y], **_marker_kw(reg, color, 34))
            texts.append(value_fmt.format(m) + ("" if len(v) > 1 else "*"))
        if show_values:
            ax.text(1.01, yrow, "   ".join(f"{t:>6}" for t in texts), transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=7.5, color=INK_2, family="monospace")
    if show_values:
        ax.text(1.01, 1.0, "   ".join(f"{h:>6}" for h in ("8q", "6q")), transform=ax.transAxes,
                ha="left", va="bottom", fontsize=7.5, color=INK, family="monospace",
                fontweight="bold")
    if ref is not None:
        ax.axvline(ref, color=INK_3, lw=1, ls="--", zorder=1)
        if ref_label:
            ax.text(ref, span - 0.55, f" {ref_label}", fontsize=7, color=INK_2, va="bottom")
    for x, label in vlines:
        ax.axvline(x, color=INK_3, lw=0.9, ls=(0, (1.5, 2)), zorder=1)
        ax.text(x, -0.55, f" {label}", fontsize=6.5, color=INK_2, va="bottom", ha="left")
    _finish_rows(ax, rows, pos, span)
    _xgrid(ax)
    ax.set_xlabel(xlabel)
    if xlim:
        ax.set_xlim(*xlim)
    if title:
        ax.set_title(title, loc="left")
    handles = [_register_handle(r) for r in regs]
    if _pt():
        note = "média e IC 95 % entre sementes (bootstrap); pontos = sementes; * = 1 execução"
        if single_ci is not None:
            note += "\nbarra fina em * = IC 95 % do conjunto de teste (Hanley–McNeil)"
    else:
        note = "mean and 95 % CI over seeds (bootstrap); dots = seeds; * = single run"
        if single_ci is not None:
            note += "\nthin bar on * = 95 % test-set CI (Hanley–McNeil)"
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0 if not vlines else 1.04),
              ncol=2, frameon=False, title=note, title_fontsize=7, alignment="left",
              borderaxespad=0.2, columnspacing=1.2, handletextpad=0.3)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# estimation plot: differences with their CI, one row per contrast
# ----------------------------------------------------------------------
def fig_contrasts(rows, xlabel, width=FULL_WIDTH, value_fmt="{:+.3f}"):
    """rows: dict(label, family, n_qubits (8, 6, or None for a 6q - 8q contrast), delta, ci_lo,
    ci_hi, p, paired=False) or dict(section="text"). Each contrast is its point estimate with its
    95 % CI and a zero line; the right column gives the difference and the p-value (paired rows
    marked with a dagger)."""
    pos, span = _row_positions(rows)
    fig, ax = plt.subplots(figsize=(width, max(0.3 * span + 1.3, 2.4)))
    ax.axvline(0, color=INK_3, lw=1, ls="--", zorder=1)
    _draw_sections(ax, rows, pos)
    regs_seen = []
    for row, y in zip(rows, pos):
        if "section" in row:
            continue
        color = FAMILY_COLORS[row["family"]]
        reg = row.get("n_qubits")
        regs_seen.append(reg)
        ax.plot([row["ci_lo"], row["ci_hi"]], [y, y], color=color, lw=2, solid_capstyle="round",
                zorder=3)
        ax.scatter([row["delta"]], [y], **_marker_kw(reg, color, 34))
        dag = "†" if row.get("paired") else " "
        p = row["p"]
        ptxt = "<0.001" if p < 0.001 else f"{p:.3f}"
        ax.text(1.01, y, f"{value_fmt.format(row['delta']):>7} {ptxt:>6}{dag}",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5,
                color=INK_2, family="monospace")
    # column header on the first row (a section header, which has no values of its own)
    ax.text(1.01, pos[0], f"{'Δ':>7} {'p':>6} ", transform=ax.get_yaxis_transform(), ha="left",
            va="center", fontsize=7.5, color=INK, family="monospace", fontweight="bold")
    _finish_rows(ax, rows, pos, span)
    _xgrid(ax)
    ax.set_xlabel(xlabel)
    lo, hi = ax.get_xlim()
    m = max(abs(lo), abs(hi))
    ax.set_xlim(-m, m)                                  # zero in the middle: sign reads at a glance
    order = [r for r in (8, 6, None) if r in regs_seen]
    handles = [_register_handle(r) for r in order]
    note = ("Δ = média e IC 95 % (bootstrap); p: Mann–Whitney, † = pareado (Wilcoxon)" if _pt() else
            "Δ = mean and 95 % CI (bootstrap); p: Mann–Whitney, † = paired (Wilcoxon)")
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(handles),
              frameon=False, title=note, title_fontsize=7, alignment="left", borderaxespad=0.2,
              columnspacing=1.2, handletextpad=0.3)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# head-to-head boxes: approach A vs approach B, one panel per comparison
# ----------------------------------------------------------------------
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


def fig_head_to_head(panels, ylabel=None, ncols=None, width=FULL_WIDTH, panel_height=2.6,
                     sharey=True, value_fmt="{:+.3f}"):
    """Two approaches side by side in every panel.

    panels: list of dict(title, a=side, b=side, paired=False, ref=(value, label) or None,
    ylabel=None), with side = dict(label, family, n_qubits, values). With paired=True the two
    value lists must be aligned by seed; each seed is then a thin line from A to B.

    Each box spans the quartiles with the median line and whiskers to the min and max (with
    5-10 seeds there is nothing to call an outlier); every seed is drawn on top. The header of
    each panel gives B - A (mean, 95 % CI), who wins (P(B > A) or B > A in k of n seeds) and p.
    """
    pt = _pt()
    n = len(panels)
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, panel_height * nrows), sharey=sharey,
                             squeeze=False)
    rng = np.random.default_rng(0)
    ref_label = None
    for k, (ax, p) in enumerate(zip(axes.flat, panels)):
        sides = [p["a"], p["b"]]
        vals = [np.asarray(s["values"], float) for s in sides]
        paired = p.get("paired", False)
        for x, (s, v) in enumerate(zip(sides, vals)):
            c = FAMILY_COLORS[s["family"]]
            bp = ax.boxplot([v], positions=[x], widths=0.42, whis=(0, 100), patch_artist=True,
                            showfliers=False, medianprops=dict(color=INK, lw=1.4),
                            whiskerprops=dict(color=c, lw=1), capprops=dict(color=c, lw=1))
            bp["boxes"][0].set(facecolor=(*plt.matplotlib.colors.to_rgb(c), 0.18), edgecolor=c, lw=1.2)
            # paired: each seed sits at the inner edge of its box, joined across the gap
            xs = np.full(len(v), 0.33 if x == 0 else 0.67) if paired else \
                x + rng.uniform(-0.08, 0.08, len(v))
            ax.scatter(xs, v, **_marker_kw(s["n_qubits"], c, 18))
        if paired:
            for va, vb in zip(*vals):
                ax.plot([0.33, 0.67], [va, vb], color=INK_3, lw=0.7, zorder=3)
        st = head_to_head_stats(vals[0], vals[1], paired=paired)
        fmt = p.get("fmt", value_fmt)
        low = p.get("lower_better", False)          # then "who wins" is stated as B < A
        rel = "<" if low else ">"
        if paired:
            k_win = st["losses"] if low else st["wins"]
            who = (f"B {rel} A: {k_win}/{st['n']} sementes" if pt else
                   f"B {rel} A: {k_win}/{st['n']} seeds")
        else:
            who = f"P(B {rel} A) = {1 - st['p_sup'] if low else st['p_sup']:.2f}"
        ptxt = f"p = {st['p']:.2g}{'†' if paired else ''}" if st["p"] >= 0.001 else "p < 0.001"
        ax.text(0.5, 1.0, f"B − A = {fmt.format(st['delta'])} "
                          f"[{fmt.format(st['ci_lo'])}; {fmt.format(st['ci_hi'])}]\n{who}; {ptxt}",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5, color=INK_2)
        if p.get("ref") is not None:
            ax.axhline(p["ref"][0], color=INK_3, lw=0.9, ls="--", zorder=1)
            ref_label = p["ref"][1]
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"{sides[0]['label']}\n(A)", f"{sides[1]['label']}\n(B)"], fontsize=7.3)
        ax.set_xlim(-0.45, 1.45)
        ax.set_title(p["title"], fontsize=8.5, pad=24)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 4), useMathText=True)
        _ygrid(ax)
        if p.get("ylabel") or (k % ncols == 0 and ylabel):
            ax.set_ylabel(p.get("ylabel") or ylabel, fontsize=8)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    note = ("caixa = quartis e mediana, hastes = mín.–máx., pontos = sementes; B − A = diferença das médias "
            "[IC 95 %]; P(B > A) = chance de uma semente de B superar uma de A; † = pareado (Wilcoxon), "
            "linhas ligam a mesma semente" if pt else
            "box = quartiles and median, whiskers = min-max, dots = seeds; B − A = difference of means "
            "[95 % CI]; P(B > A) = chance a seed of B beats a seed of A; † = paired (Wilcoxon), lines join "
            "the same seed")
    if ref_label:
        note = f"{'tracejado' if pt else 'dashed'} = {ref_label}; " + note
    import textwrap

    lines = textwrap.wrap(note, 125)
    fig.text(0.5, 0.005, "\n".join(lines), ha="center", va="bottom", fontsize=6.3, color=INK_2)
    fig.tight_layout(h_pad=1.2, rect=(0, (0.11 * len(lines)) / (panel_height * nrows), 1, 1))
    return fig


# ----------------------------------------------------------------------
# paired slopes: per-seed lines across stages, one panel per group
# ----------------------------------------------------------------------
def fig_slopes(panels, stages, ylabel=None, title=None, ref=None, ref_label=None,
               width=FULL_WIDTH, height=2.8, ncols=None):
    """panels: list of dict(title, family, n_qubits, df) with one column per stage key in
    `stages` ({key: tick label}) and one row per seed. Thin lines = seeds, thick = mean, with
    the per-stage 95 % CI as error bars. Shared y axis.

    Optional per panel: deltas=[(key_from, key_to, stats)] draws a bracket between two stages
    labelled with stats["delta"] [ci_lo; ci_hi]; ref=(value, label) draws a dashed line.
    ncols: panels per row (default: all in one row); height is per row.
    """
    keys = list(stages)
    ncols = ncols or len(panels)
    nrows = int(np.ceil(len(panels) / ncols))
    fig, grid = plt.subplots(nrows, ncols, figsize=(width, height * nrows), sharey=True, squeeze=False)
    axes = list(grid.flat)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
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
        r = p.get("ref", (ref, ref_label) if ref is not None else None)
        if r is not None:
            ax.axhline(r[0], color=INK_3, lw=1, ls="--", zorder=1)
            if r[1]:
                ax.text(len(keys) - 0.45, r[0], r[1], fontsize=6.5, color=INK_2, ha="right",
                        va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels([stages[k] for k in keys], fontsize=8)
        ax.set_xlim(-0.3, len(keys) - 0.4)
        ax.set_title(f"{p['title']}\n(n = {len(vals)})", fontsize=8)
    if any(p.get("deltas") for p in panels):
        lo, hi = axes[0].get_ylim()
        axes[0].set_ylim(lo, hi + 0.32 * (hi - lo))    # headroom for the brackets
        from matplotlib.transforms import blended_transform_factory
        for ax, p in zip(axes, panels):
            tr = blended_transform_factory(ax.transData, ax.transAxes)
            for level, (k0, k1, s) in enumerate(sorted(p.get("deltas", []),
                                                       key=lambda d: keys.index(d[1]) - keys.index(d[0]))):
                j0, j1 = keys.index(k0), keys.index(k1)
                yb = 0.86 + 0.09 * level
                ax.plot([j0, j0, j1, j1], [yb - 0.025, yb, yb, yb - 0.025], color=INK_2, lw=0.7,
                        transform=tr, clip_on=False)
                ax.text(j0 - 0.22, yb + 0.008,
                        f"Δ {s['delta']:+.3f} [{s['ci_lo']:+.2f}; {s['ci_hi']:+.2f}]",
                        transform=tr, ha="left", va="bottom", fontsize=6.3, color=INK)
    for row in grid:
        row[0].set_ylabel(ylabel or _t("auc"))
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# training dynamics of the QSVDD, every seed (no dual axis)
# ----------------------------------------------------------------------
def fig_training_dynamics(histories, best_steps, n_qubits, family="qsvdd", width=HALF_WIDTH * 1.45,
                          height=3.6, smooth=10):
    """histories: list of history DataFrames (step, loss, val_auc), one per seed; best_steps: the
    early-stopping step of each seed. Top: SVDD cost (running median over `smooth` steps, log
    scale); bottom: validation AUC. Thin lines = seeds, thick = median across seeds, markers = the
    step each seed's early stopping picked."""
    pt = _pt()
    color = FAMILY_COLORS[family]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(width, height), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1, 1.25]))
    losses, vals = [], []
    for h in histories:
        lh = h.dropna(subset=["loss"]).set_index("step")["loss"]
        sm = lh.rolling(smooth, min_periods=1, center=True).median()
        a1.plot(sm.index, sm.values, color=color, alpha=0.3, lw=0.7)
        losses.append(sm)
        vh = h.dropna(subset=["val_auc"]).set_index("step")["val_auc"]
        a2.plot(vh.index, vh.values, color=color, alpha=0.3, lw=0.7)
        vals.append(vh)
    import pandas as pd

    L, V = pd.concat(losses, axis=1), pd.concat(vals, axis=1)
    a1.plot(L.index, L.median(axis=1), color=color, lw=2)
    a2.plot(V.index, V.median(axis=1), color=color, lw=2,
            label="mediana das sementes" if pt else "median across seeds")
    for vh, b in zip(vals, best_steps):
        k = vh.index[np.argmin(np.abs(vh.index - b))]
        a2.scatter([k], [vh.loc[k]], **_marker_kw(n_qubits, INK, 16))
    a2.scatter([], [], **_marker_kw(n_qubits, INK, 16),
               label="passo escolhido (melhor AUC val.)" if pt else "selected step (best val. AUC)")
    a1.set_yscale("log")
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    def _sci(v, _):
        m, e = f"{v:.0e}".split("e")
        return rf"${m}\times10^{{{int(e)}}}$" if m != "1" else rf"$10^{{{int(e)}}}$"

    a1.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))     # labelled ticks inside one decade
    a1.yaxis.set_major_formatter(FuncFormatter(_sci))
    a1.yaxis.set_minor_formatter(NullFormatter())
    a1.set_ylabel(f"Custo SVDD\n(mediana móvel, {smooth} passos)" if pt else
                  f"SVDD cost\n(running median, {smooth} steps)", fontsize=8)
    a2.set_ylabel("AUC de validação" if pt else "Validation AUC")
    a2.set_xlabel("Passo de treino" if pt else "Training step")
    for a in (a1, a2):
        _ygrid(a)
    a2.legend(fontsize=6.8, frameon=False, loc="lower right", handletextpad=0.3)
    a1.set_title(f"{register_label(n_qubits)}, {len(histories)} {'sementes' if pt else 'seeds'}",
                 fontsize=8.5)
    fig.align_ylabels([a1, a2])
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# validation vs test: selection optimism, one panel per group
# ----------------------------------------------------------------------
def fig_val_vs_test(groups, width=FULL_WIDTH):
    """groups: list of dict(label, family, n_qubits, val, test). One panel per group (shared,
    equal axes, y = x dashed); seeds as points, the seed picked by the best validation AUC ringed;
    each panel states the Spearman rho between val and test and the mean gap val - test."""
    from scipy.stats import spearmanr

    pt = _pt()
    n = len(groups)
    fig, axes = plt.subplots(1, n, figsize=(width, width / n + 0.6), sharex=True, sharey=True,
                             squeeze=False)
    axes = axes[0]
    allv = np.concatenate([np.r_[np.asarray(g["val"], float), np.asarray(g["test"], float)]
                           for g in groups])
    lo, hi = allv.min() - 0.01, allv.max() + 0.01
    for ax, g in zip(axes, groups):
        color = FAMILY_COLORS[g["family"]]
        val, test = np.asarray(g["val"], float), np.asarray(g["test"], float)
        ax.plot([lo, hi], [lo, hi], color=INK_3, ls="--", lw=1, zorder=1)
        ax.scatter(val, test, **_marker_kw(g["n_qubits"], color, 24))
        k = int(np.argmax(val))
        ax.scatter([val[k]], [test[k]], s=140, facecolors="none", edgecolors=INK, lw=1, zorder=5)
        rho = spearmanr(val, test).statistic
        ax.text(0.97, 0.04, f"ρ = {rho:+.2f}\nval − {'teste' if pt else 'test'} = {(val - test).mean():+.3f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK_2)
        ax.set_title(f"{g['label']} (n = {len(val)})", fontsize=8.5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("AUC de validação" if pt else "Validation AUC")
    axes[0].set_ylabel("AUC de teste" if pt else "Test AUC")
    axes[0].text(0.03, 0.97, "y = x", transform=axes[0].transAxes, fontsize=7, color=INK_2, va="top")
    ring = plt.Line2D([], [], ls="", marker="o", markersize=10, markerfacecolor="none",
                      markeredgecolor=INK, label="semente escolhida pela validação" if pt else
                      "seed picked by validation")
    fig.legend(handles=[ring], loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=False,
               fontsize=7.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


# ----------------------------------------------------------------------
# QSVDD sensitivity sweeps (single seed per point), 8q and 6q overlaid
# ----------------------------------------------------------------------
def _seed_band(ax, values, n_qubits):
    v = np.asarray(values, float)
    m, sd = v.mean(), v.std(ddof=1)
    ax.axhspan(m - sd, m + sd, color=BAND, alpha=0.45, lw=0, zorder=0)
    ax.axhline(m, color=INK_3, lw=0.8, ls="-" if n_qubits == 8 else (0, (3, 2)), zorder=1)


def _band_handle():
    from matplotlib.patches import Patch

    return Patch(facecolor=BAND, alpha=0.45, edgecolor="none",
                 label="configuração de referência, 10 sementes: média ± dp" if _pt() else "Q1, 10 seeds: mean ± sd")


def fig_sensitivity(sweeps, refs=None, bands=None, width=FULL_WIDTH, height=2.6, ref_label=None):
    """sweeps: {n_qubits: dict(q2=df, q3=df, q4=df)} as engine.qsvdd.load returns them.
    refs: optional {n_qubits: (n_train, values)} drawn on the Q3 panel (e.g. QAS at n = 200),
    nudged right of n_train so it does not hide the QSVDD point there; ref_label names it in the
    legend (default: QAS-TPE at n = 200).
    bands: optional {n_qubits: per-seed test AUCs of the reference configuration (Q1)}, drawn on
    every panel as mean ± sd: the seed-to-seed scale against which single-seed points are read."""
    pt = _pt()
    spec = (("q2", "latent_dim", xfig.t("x_latent_dim"), "dimensão latente" if pt else "Q2: latent dim"),
            ("q3", "n_train", "Nº de imagens de treino" if pt else "Training images",
             "tamanho do treino" if pt else "Q3: training size"),
            ("q4", "depol_p", "p de despolarização" if pt else "depolarizing p",
             "nível de ruído (inferência)" if pt else "Q4: noise (inference)"))
    fig, axes = plt.subplots(1, 3, figsize=(width, height), sharey=True)
    color = FAMILY_COLORS["qsvdd"]
    for ax, (key, xcol, xlabel, title) in zip(axes, spec):
        for reg, vals in (bands or {}).items():
            _seed_band(ax, vals, reg)
        for reg, d in sweeps.items():
            df = d[key].sort_values(xcol)
            ax.plot(df[xcol], df["test_auc"], color=color, lw=1, alpha=0.6,
                    ls="-" if reg == 8 else (0, (3, 2)), zorder=2)
            ax.scatter(df[xcol], df["test_auc"], **_marker_kw(reg, color, 28))
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=8.5)
        _ygrid(ax)
    axes[1].set_xscale("log")
    c = FAMILY_COLORS["qas"]
    for i, (reg, (n, vals)) in enumerate((refs or {}).items()):
        m, lo, hi = mean_ci(vals)
        xn = n * (1.15 + 0.15 * i)
        axes[1].plot([xn, xn], [lo, hi], color=c, lw=2, zorder=3)
        axes[1].scatter([xn], [m], **_marker_kw(reg, c, 30))
    axes[0].set_ylabel(_t("auc"))
    handles = [plt.Line2D([], [], color=color, ls="-" if r == 8 else (0, (3, 2)),
                          marker=REGISTERS[r]["marker"],
                          markerfacecolor=color if REGISTERS[r]["filled"] else "white",
                          markeredgecolor=color, label=register_label(r)) for r in sweeps]
    if bands:
        handles.append(_band_handle())
    if refs:
        handles.append(plt.Line2D([], [], color=c, lw=2, marker="o", markersize=5,
                                  label=ref_label or ("QAS-TPE, n = 200: média e IC 95 %" if pt else
                                                      "QAS (TPE), n = 200: mean and 95 % CI")))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.1),
               title="QSVDD, 1 semente por ponto" if pt else "QSVDD, one seed per point",
               title_fontsize=7.5, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    return fig


def fig_qsvdd_vs_dsvdd(q5, bands=None, width=FULL_WIDTH, height=2.6):
    """Q5: QSVDD and the classical DSVDD by latent_dim, one panel per register. bands: optional
    {n_qubits: Q1 per-seed test AUCs}, drawn as the QSVDD seed-to-seed mean ± sd."""
    pt = _pt()
    fig, axes = plt.subplots(1, len(q5), figsize=(width, height), sharey=True, squeeze=False)
    for ax, (reg, df) in zip(axes[0], q5.items()):
        if bands and reg in bands:
            _seed_band(ax, bands[reg], reg)
        df = df.sort_values("latent_dim")
        for col, fam in (("qsvdd_test_auc", "qsvdd"), ("test_auc", "classical")):
            c = FAMILY_COLORS[fam]
            ax.plot(df["latent_dim"], df[col], color=c, lw=1, alpha=0.7)
            ax.scatter(df["latent_dim"], df[col], **_marker_kw(reg, c, 28))
        ax.set_title(register_label(reg), fontsize=8.5)
        ax.set_xlabel(xfig.t("x_latent_dim"))
        ax.set_xticks(df["latent_dim"])
        _ygrid(ax)
    axes[0][0].set_ylabel(_t("auc"))
    labels = ["QSVDD (75 parâmetros)" if pt else "QSVDD (75 params)",
              "DSVDD clássico" if pt else "classical DSVDD"]
    handles = [plt.Line2D([], [], ls="-", marker="o", color=FAMILY_COLORS[f], label=lab)
               for f, lab in zip(("qsvdd", "classical"), labels)]
    if bands:
        handles.append(_band_handle())
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.06), fontsize=7.5,
               title="1 execução por ponto; marcador = registro" if pt else
               "one run per point; marker = register", title_fontsize=7.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


# ----------------------------------------------------------------------
# paired differences (forest of deltas with CI), e.g. the Q6 centre ablation
# ----------------------------------------------------------------------
def fig_delta_forest(panels, rows, xlabel, width=FULL_WIDTH, sharex=True):
    """panels: {panel title: {row label: dict(delta, ci_lo, ci_hi, p_wilcoxon, n_qubits)}};
    rows: row labels top to bottom. With sharex (default) every panel uses the same x axis, so
    the size of an effect can be compared across panels; 0 is marked."""
    fig, axes = plt.subplots(1, len(panels), figsize=(width, 0.42 * len(rows) + 1.1),
                             sharey=True, sharex=sharex, squeeze=False)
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
                        textcoords="offset points", va="center", fontsize=6.8, color=INK_2)
        ax.axvline(0, color=INK_3, lw=1, ls="--", zorder=1)
        ax.set_title(ptitle, fontsize=8.5)
        ax.set_xlabel(xlabel)
        _xgrid(ax)
    for ax in (axes[:1] if sharex else axes):
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + 0.22 * (hi - lo))   # room for the p labels
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels(rows)
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    for ax in axes:
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# ROC: mean curve with the seed band, the protocol-selected seed dashed; one panel per register
# ----------------------------------------------------------------------
def fig_roc_panels(panels, width=FULL_WIDTH):
    """panels: {n_qubits: [dict(label, family, curves=[(y, scores), ...], selected=index,
    selected_label=optional)]}.
    Per model: the vertically averaged ROC over seeds (mean TPR on a common FPR grid), the band
    of the 2.5-97.5 % seed percentiles, and one highlighted seed (the one the protocol selects,
    or e.g. the median seed when nothing is selected) as a thin dashed line."""
    pt = _pt()
    grid = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(1, len(panels), figsize=(width, width / len(panels) + 1.25),
                             squeeze=False)
    for ax, (reg, models) in zip(axes[0], panels.items()):
        for m in models:
            color = FAMILY_COLORS[m["family"]]
            tprs, aucs = [], []
            for y, s in m["curves"]:
                fpr, tpr, _ = roc_curve(y, s)
                t = np.interp(grid, fpr, tpr)
                t[0] = 0.0
                tprs.append(t)
                aucs.append(roc_auc_score(y, s))
            tprs = np.array(tprs)
            lo, hi = np.percentile(tprs, [2.5, 97.5], axis=0)
            ax.fill_between(grid, lo, hi, color=color, alpha=0.15, lw=0)
            ax.plot(grid, tprs.mean(axis=0), color=color, lw=2,
                    label=f"{m['label']}: {'média' if pt else 'mean'} {np.mean(aucs):.3f}; "
                          f"{m.get('selected_label', 'escolhida' if pt else 'selected')} "
                          f"{aucs[m['selected']]:.3f} (n={len(aucs)})")
            y, s = m["curves"][m["selected"]]
            fpr, tpr, _ = roc_curve(y, s)
            ax.plot(fpr, tpr, color=color, lw=0.9, ls=(0, (3, 2)))
        ax.plot([0, 1], [0, 1], color=INK_3, ls="--", lw=1)
        ax.set_aspect("equal")
        ax.set_xlabel(_t("fpr"))
        ax.set_title(register_label(reg), fontsize=8.5)
        ax.legend(fontsize=6.8, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.2),
                  handlelength=1.5, title="AUC de teste" if pt else "Test AUC", title_fontsize=6.8,
                  alignment="left")
    axes[0][0].set_ylabel(_t("tpr"))
    fig.text(0.01, 0.005, "linha = média das sementes (TPR médio por FPR); faixa = 2,5–97,5 % das sementes; "
                          "tracejado = semente escolhida pelo protocolo" if pt else
             "line = mean over seeds (mean TPR per FPR); band = 2.5-97.5 % of the seeds; "
             "dashed = seed the protocol selects", fontsize=6.5, color=INK_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


# ----------------------------------------------------------------------
# data and scores, coloured by test-set class (CLASS_COLORS, never a family colour)
# ----------------------------------------------------------------------
def fig_plus_overlap(panels, width=FULL_WIDTH):
    """|<+...+|x>|^2 per test class: panels {n_qubits: (overlap, y_anomaly)}."""
    pt = _pt()
    fig, axes = plt.subplots(1, len(panels), figsize=(width, 2.4), squeeze=False)
    for ax, (reg, (ov, y)) in zip(axes[0], panels.items()):
        lo = np.floor(np.quantile(ov, 0.01) * 50) / 50       # 1 % tail clipped from the view
        bins = np.linspace(lo, 1, 40)
        for cls, key in ((0, "target"), (1, "anomaly")):
            c = CLASS_COLORS[key]
            v = ov[y == cls]
            ax.hist(v, bins=bins, density=True, histtype="stepfilled", alpha=0.3, color=c)
            ax.hist(v, bins=bins, density=True, histtype="step", lw=1.2, color=c, ls=CLASS_LS[key],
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


def fig_score_dists(panels, width=HALF_WIDTH * 1.45, height=2.4, n_bins=40):
    """Anomaly-score distribution per test class, one panel per dict(title, y, scores).

    Both classes share the bins and each is normalised to its own size (fraction of the class),
    so the overlap is read directly. Strictly positive scores (QSVDD squared distances, heavy
    right tail) get log-spaced bins on a log axis; signed scores (QAS: distance minus radius) get
    linear bins over their 1-99 % quantiles, with the images outside counted on the panel."""
    pt = _pt()
    fig, axes = plt.subplots(1, len(panels), figsize=(width * len(panels), height), squeeze=False)
    for ax, p in zip(axes[0], panels):
        s, y = np.asarray(p["scores"], float), np.asarray(p["y"])
        if (s > 0).all():
            lo, hi = np.quantile(s, 0.005), s.max()
            bins = np.geomspace(lo, hi, n_bins)
            ax.set_xscale("log")
            n_out = int((s < lo).sum())
        else:
            lo, hi = np.quantile(s, [0.01, 0.99])
            bins = np.linspace(lo, hi, n_bins)
            n_out = int(((s < lo) | (s > hi)).sum())
            ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        for cls, key in ((0, "target"), (1, "anomaly")):
            v = s[y == cls]
            c = CLASS_COLORS[key]
            w = np.full(len(v), 1 / len(v))
            ax.hist(v, bins=bins, weights=w, histtype="stepfilled", alpha=0.3, color=c)
            ax.hist(v, bins=bins, weights=w, histtype="step", lw=1.2, color=c, ls=CLASS_LS[key],
                    label=xfig.CLASS_LABELS[key][xfig.LANG])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
        note = f"AUC = {roc_auc_score(y, s):.3f}"
        if n_out:
            note += f"\n{n_out} {'imagens fora da vista' if pt else 'images not shown'}"
        ax.text(0.98, 0.97, note, transform=ax.transAxes, ha="right", va="top", fontsize=7,
                color=INK_2)
        ax.set_title(p["title"], fontsize=8.5)
        ax.set_xlabel("Escore de anomalia (maior = mais anômalo)" if pt else
                      "Anomaly score (higher = more anomalous)")
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    axes[0][0].set_ylabel("Fração das imagens da classe" if pt else "Fraction of the class")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# circuits: the winning QAS architectures as one matrix, and the resource counts
# ----------------------------------------------------------------------
def arch_rotations(arch, n_qubits, gate_set="rxry"):
    """[[rotation name per qubit] per layer] of an architecture string such as "37-200"."""
    from engine.qas.search_space import build_space

    space = build_space(n_qubits, gate_set)
    return [list(space[int(b)][0]) for b in arch.split("-")]


def fig_arch_matrix(groups, width=FULL_WIDTH):
    """groups: list of dict(label, n_qubits, archs, seeds, gate_set="rxry"). One panel per group:
    rows = seeds, columns = (layer, qubit), each cell the rotation the winner put there (RY dark,
    RX light, letter inside). The CNOT ring is fixed, so this is the whole architecture."""
    pt = _pt()
    shade = {"ry": INK_2, "rx": GRID, "rz": INK_3}
    text_c = {"ry": "white", "rx": INK, "rz": INK}
    heights = [len(g["archs"]) + 1.6 for g in groups]
    fig, axes = plt.subplots(len(groups), 1, figsize=(width, 0.2 * sum(heights) + 0.3),
                             gridspec_kw=dict(height_ratios=heights), squeeze=False)
    max_cols = max(len(arch_rotations(g["archs"][0], g["n_qubits"], g.get("gate_set", "rxry")))
                   * g["n_qubits"] for g in groups)
    for ax, g in zip(axes[:, 0], groups):
        nq = g["n_qubits"]
        mats = [arch_rotations(a, nq, g.get("gate_set", "rxry")) for a in g["archs"]]
        n_layers = len(mats[0])
        n_ry = n_tot = 0
        for i, layers in enumerate(mats):
            for li, rots in enumerate(layers):
                for q, r in enumerate(rots):
                    xc = li * (nq + 0.4) + q
                    ax.add_patch(plt.Rectangle((xc - 0.45, i - 0.42), 0.9, 0.84, color=shade[r], lw=0))
                    ax.text(xc, i, r[1].upper(), ha="center", va="center", fontsize=6,
                            color=text_c[r])
                    n_ry += r == "ry"
                    n_tot += 1
        ax.set_xlim(-0.6, max_cols + 0.4 * (n_layers - 1) + 0.2)
        ax.set_ylim(len(mats) - 0.5, -0.5)
        ax.set_yticks(range(len(mats)))
        ax.set_yticklabels([f"s{s}" for s in g["seeds"]], fontsize=6.5)
        ax.set_xticks([li * (nq + 0.4) + q for li in range(n_layers) for q in range(nq)])
        ax.set_xticklabels([str(q) for _ in range(n_layers) for q in range(nq)], fontsize=6)
        for li in range(n_layers):
            ax.text(li * (nq + 0.4) + (nq - 1) / 2, -0.75, f"{'camada' if pt else 'layer'} {li + 1}",
                    ha="center", va="bottom", fontsize=6.5, color=INK_2)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{g['label']}: RY em {100 * n_ry / n_tot:.0f} % das posições" if pt else
                     f"{g['label']}: RY in {100 * n_ry / n_tot:.0f} % of the slots",
                     loc="left", fontsize=8, pad=12)
    axes[-1, 0].set_xlabel("qubit" if pt else "qubit", fontsize=7.5)
    fig.tight_layout(h_pad=0.6)
    return fig


def fig_resources(table, width=FULL_WIDTH, height=2.1):
    """Parameters, CNOTs and depth of each circuit family: one bar per (model, register), rows of
    `table` as built from qsvdd_resources / qas_resources (per-seed QAS rows must agree)."""
    pt = _pt()
    keys = ("n_params", "cnots", "depth")
    fam = {"QSVDD (QCNN)": "qsvdd", "QAS TPE": "qas", "QAS aleatória": "qas_random", "QAS-TPE": "qas", "QAS-aleatória": "qas_random",
           "QAS random": "qas_random"}
    g = table.groupby(["model", "n_qubits"], sort=False)
    assert (g[list(keys)].nunique() == 1).all().all(), "per-seed resource counts disagree"
    t = g[list(keys)].first().reset_index()
    t = t.sort_values(["model", "n_qubits"], key=lambda c: c.map(
        {"QSVDD (QCNN)": 0, "QAS TPE": 1, "QAS aleatória": 2, "QAS-TPE": 1, "QAS-aleatória": 2}) if c.name == "model" else -c,
        ignore_index=True)
    labels = [f"{m.replace(' (QCNN)', '')}, {q}q" for m, q in zip(t["model"], t["n_qubits"])]
    fig, axes = plt.subplots(1, 3, figsize=(width, height), sharey=True)
    y = np.arange(len(t))
    for ax, key in zip(axes, keys):
        for i, row in t.iterrows():
            c = FAMILY_COLORS[fam.get(row["model"], "reference")]
            filled = REGISTERS[int(row["n_qubits"])]["filled"]
            ax.barh(i, row[key], height=0.62, color=c if filled else "white", edgecolor=c, lw=1.3)
            ax.text(row[key], i, f" {int(row[key])}", va="center", fontsize=7, color=INK_2)
        ax.set_title(_t(key), fontsize=8.5)
        ax.set_xlim(0, t[key].max() * 1.22)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        _xgrid(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=7.5)
    axes[0].set_ylim(len(t) - 0.5, -0.5)
    fig.tight_layout()
    return fig
