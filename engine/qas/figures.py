"""Figures for one QAS pipeline folder (a engine.qas.load.PipelineRun).

House style of engine.common.style (Arial 9 pt, figure at the thesis width, constrained layout,
decimal comma, palette: Top-50 / Pareto front in the QAS orange, the rest in gray), applied by
@thesis_figure; the label language follows engine.common.figures.LANG ("pt" or "en").
Every function returns the figure; saving is left to the caller (run.log_figure or
engine.common.figures.save_tcc_figure).
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from engine.common import figures as xfig
from engine.common.style import (BAND, FAMILY_COLORS, FONT_PT, FULL_WIDTH, INK, SMALL_PT, fmt_g, fmt_num,
                                 thesis_figure)

QAS_C, REST_C = FAMILY_COLORS["qas"], FAMILY_COLORS["classical"]

_L = {
    "val_loss":   {"pt": "Perda proxy de validação", "en": "Validation proxy loss"},
    "test_auc":   {"pt": "AUC de teste (diagnóstico)", "en": "Test AUC (diagnostic)"},
    "auc":        {"pt": "AUC de teste", "en": "Test AUC"},
    "seed":       {"pt": "semente", "en": "seed"},
    "proxy_t":    {"pt": "Proxy × AUC por semente", "en": "Proxy vs. AUC by seed"},
    "top_t":      {"pt": "Top-50 pela proxy × demais arquiteturas", "en": "Top-50 by proxy vs. the rest"},
    "top":        {"pt": "Top-50", "en": "Top-50"},
    "rest":       {"pt": "demais", "en": "rest"},
    "entangle":   {"pt": "Entropia de emaranhamento (bits)", "en": "Entanglement entropy (bits)"},
    "pareto_t":   {"pt": "Perda proxy × emaranhamento (semente {s})",
                   "en": "Proxy loss vs. entanglement (seed {s})"},
    "cands":      {"pt": "candidatas", "en": "candidates"},
    "front":      {"pt": "frente de Pareto (não decide)", "en": "Pareto front (never decides)"},
    "winner":     {"pt": "vencedora (menor perda proxy)", "en": "winner (lowest proxy loss)"},
    "tune_t":     {"pt": "Ajuste de C × γ (semente {s}): {v}", "en": "C × γ tuning (seed {s}): {v}"},
    "epoch":      {"pt": "Época", "en": "Epoch"},
    "train_t":    {"pt": "Treino final: perda de validação", "en": "Final training: validation loss"},
    "stages_t":   {"pt": "AUC de teste por estágio", "en": "Test AUC by stage"},
    "supernet":   {"pt": "supernet (vencedora)", "en": "supernet (winner)"},
    "tune":       {"pt": "ajuste fino", "en": "fine tuning"},
    "final":      {"pt": "treino final", "en": "final training"},
}


def _t(key, **fmt):
    text = _L[key][xfig.LANG]
    return text.format(**fmt) if fmt else text


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def _num(x, d=3):
    return fmt_num(x, d) if xfig.LANG == "pt" else f"{x:.{d}f}"


def _g(x, d=3):
    return fmt_g(x, d) if xfig.LANG == "pt" else f"{x:.{d}g}"


def _size(w, h, min_h=0.0):
    """The thesis width with the aspect ratio the figure always had (w x h inches)."""
    return FULL_WIDTH, max(FULL_WIDTH * h / w, min_h)


def _grid(n, size=3.2):
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=_size(size * cols + 0.6, size * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


@thesis_figure
def fig_stage_aucs(run):
    """Per seed: test AUC of the winner under the supernet weights, after tuning, after
    final training (all diagnostics; nothing here was used for selection)."""
    df = run.summary().sort_values("seed")
    x = np.arange(len(df))
    w = 0.27
    fig, ax = plt.subplots(figsize=_size(7, 4))
    for i, (col, key) in enumerate((("supernet_test_auc", "supernet"), ("tune_test_auc", "tune"),
                                     ("final_test_auc", "final"))):
        ax.bar(x + (i - 1) * w, df[col], w, label=_t(key))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{_t('seed')} {s}\n{a}" for s, a in zip(df["seed"], df["arch"])], fontsize=SMALL_PT)
    ax.set_ylabel(_t("auc"))
    ax.set_ylim(0.5, 1.0)
    ax.set_title(_t("stages_t"))
    ax.legend(frameon=False, fontsize=SMALL_PT, ncol=3, loc="upper left")
    _clean(ax)
    return fig


@thesis_figure
def fig_proxy_vs_auc(run, seeds=None):
    """Searched architectures: validation proxy loss against test AUC, Spearman in the title."""
    seeds = run.seeds if seeds is None else seeds
    fig, axes = _grid(len(seeds))
    for ax, seed in zip(axes, seeds):
        df = run.candidates(seed)
        rho, p = stats.spearmanr(df["validation_loss"], df["test_auc"])
        top = df["group"] == "Top-50"
        ax.scatter(df.loc[~top, "validation_loss"], df.loc[~top, "test_auc"], s=6, alpha=0.4,
                   color=REST_C, label=_t("rest"))
        ax.scatter(df.loc[top, "validation_loss"], df.loc[top, "test_auc"], s=8, alpha=0.8,
                   color=QAS_C, label=_t("top"))
        ax.set_xscale("log")
        ax.set_title(f"{_t('seed')} {seed}: ρ={_num(rho, 2)} (p={_g(p, 1)})", fontsize=SMALL_PT)
        ax.set_xlabel(_t("val_loss"), fontsize=SMALL_PT)
        ax.set_ylabel(_t("test_auc"), fontsize=SMALL_PT)
        _clean(ax)
    axes[0].legend(fontsize=SMALL_PT, frameon=False)
    fig.suptitle(_t("proxy_t"))
    return fig


@thesis_figure
def fig_top50_vs_rest(run, seeds=None):
    """Test AUC of the 50 best architectures by proxy loss against all the others."""
    seeds = run.seeds if seeds is None else seeds
    data, pos, labels = [], [], []
    for i, seed in enumerate(seeds):
        df = run.candidates(seed)
        top = df["group"] == "Top-50"
        data += [df.loc[top, "test_auc"], df.loc[~top, "test_auc"]]
        pos += [3 * i, 3 * i + 1]
        labels.append(f"{_t('seed')}\n{seed}")
    fig, ax = plt.subplots(figsize=_size(max(5, 1.6 * len(seeds)), 4, min_h=2.6))   # 10 seeds: not flatter than 2.6 in
    bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=False)
    for j, box in enumerate(bp["boxes"]):
        box.set(facecolor=QAS_C if j % 2 == 0 else BAND, edgecolor=INK)
    for k in ("medians", "whiskers", "caps"):
        for line in bp[k]:
            line.set_color(INK)
    ax.set_xticks([3 * i + 0.5 for i in range(len(seeds))])
    ax.set_xticklabels(labels)
    ax.set_ylabel(_t("test_auc"))
    ax.set_title(_t("top_t"))
    ax.legend([bp["boxes"][0], bp["boxes"][1]], [_t("top"), _t("rest")], frameon=False)
    _clean(ax)
    return fig


@thesis_figure
def fig_pareto(run, seed):
    """Candidates in (validation loss, entanglement), the Pareto front and the winner.

    All blocks share the same fixed CNOT ring, so the cnots objective is constant, and the
    tie-break is the validation loss: the lowest-loss candidate is always on the front and is
    always the winner. The front is drawn as a diagnostic only; it never decides.
    """
    df, front, win = run.candidates(seed), run.pareto_front(seed), run.winner(seed)
    fig, ax = plt.subplots(figsize=_size(6, 4.2))
    ax.scatter(df["validation_loss"], df["entanglement"], s=6, color=REST_C, alpha=0.5,
               label=_t("cands"))
    f = front.sort_values("validation_loss")
    ax.plot(f["validation_loss"], f["entanglement"], "o-", color=QAS_C, ms=4,
            label=_t("front"))
    ax.scatter([win["validation_loss"]], [win["entanglement"]], marker="*", s=220,
               color=INK, zorder=5, label=f"{_t('winner')} {win['subnet']}")
    ax.set_xscale("log")
    ax.set_xlabel(_t("val_loss"))
    ax.set_ylabel(_t("entangle"))
    ax.set_title(_t("pareto_t", s=seed))
    ax.legend(frameon=False, fontsize=SMALL_PT)
    _clean(ax)
    return fig


@thesis_figure
def fig_tuning_heatmaps(run, seed):
    """C × γ grid of the tuning stage: validation loss (the selection criterion) and test AUC."""
    grid = run.tuning_grid(seed)
    best = run.tuning(seed)
    fig, axes = plt.subplots(1, 2, figsize=_size(9, 3.6))
    for ax, (col, cmap, label) in zip(axes, (("validation_loss", "viridis_r", _t("val_loss")),
                                             ("test_auc", "magma", _t("test_auc")))):
        piv = grid.pivot(index="C", columns="gamma_lambda", values=col).sort_index(ascending=False)
        im = ax.imshow(piv.values, cmap=cmap, aspect="auto")
        ax.set_xticks(range(piv.shape[1]))
        ax.set_xticklabels([_g(v) for v in piv.columns])
        ax.set_yticks(range(piv.shape[0]))
        ax.set_yticklabels([_g(v) for v in piv.index])
        ax.grid(False)
        ax.set_xlabel("γ")
        ax.set_ylabel("C")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                mark = " ★" if (piv.index[i] == best["best_C"] and
                                piv.columns[j] == best["best_gamma_lambda"]) else ""
                r, g, b_, _ = im.cmap(im.norm(v))
                ink = "black" if 0.299 * r + 0.587 * g + 0.114 * b_ > 0.5 else "white"
                ax.text(j, i, f"{_g(v)}{mark}", ha="center", va="center", fontsize=7, color=ink)
        ax.set_title(label, fontsize=FONT_PT)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(_t("tune_t", s=seed, v=best["architecture"]))
    return fig


@thesis_figure
def fig_training_curves(run, seeds=None):
    """Validation loss per epoch of the final training, one line per seed."""
    seeds = run.seeds if seeds is None else seeds
    fig, ax = plt.subplots(figsize=_size(7, 4))
    for seed in seeds:
        rec = run.train_records(seed)
        arch = run.train_args(seed).get("arch", "")
        ax.plot(rec["valid_loss"], lw=1, label=f"{_t('seed')} {seed} ({arch}): AUC {_num(rec['test_auc'])}")
    ax.set_yscale("log")
    ax.set_xlabel(_t("epoch"))
    ax.set_ylabel(_t("val_loss"))
    ax.set_title(_t("train_t"))
    ax.legend(frameon=False, fontsize=SMALL_PT)
    _clean(ax)
    return fig


def draw_architecture(arch, n_qubits=8, n_layers=2, params=None, **kwargs):
    """qml.draw_mpl of a searched architecture ("37-200") with the given or zero parameters, gate by
    gate. The notebooks draw architectures with engine.compare.fig_qas_architecture instead (distinct
    layers, house style); this stays for a gate-level look."""
    import pennylane as qml

    from engine.qas.model import CircuitModel

    model = CircuitModel(qml.device("default.qubit", wires=n_qubits), n_qubits, 1, n_layers, arch)
    p = np.zeros((n_layers, n_qubits)) if params is None else np.asarray(params)
    x = np.ones(2 ** n_qubits) / 2 ** (n_qubits / 2)
    fig, ax = qml.draw_mpl(model._qnode, **kwargs)(
        x, p, n_qubits=n_qubits, n_encode_layers=1, n_layers=n_layers, arch=tuple(model.arch))
    return fig, ax
