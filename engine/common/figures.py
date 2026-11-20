"""Standard per-run figures for the QSVDD experiments.

Four figures are generated for every run so that results are visually comparable
across runs without hand-rolled plotting in each notebook cell:

``fig_loss_val_auc``  SVDD loss and validation AUC on twin axes -- the evidence that
                      the objective and the metric pull in opposite directions.
``fig_roc``           ROC curve with the AUC in the legend.
``fig_score_hist``    anomaly-score distributions, one histogram per true class.
``fig_params``        the 75 trained parameters, split into the five SU(4) conv blocks.

Three extra helpers cover the sweep experiments: ``fig_sweep`` (AUC against a swept
variable), ``fig_grouped_bar`` (QSVDD against a classical baseline) and ``fig_paired``
(per-seed slope plot for a paired A/B ablation, e.g. the Q6 center comparison).

Style: the house style of ``engine.common.style`` (Arial 9 pt, figure at the thesis width,
constrained layout, decimal comma, house palette: pneumonia red, normal violet, QSVDD blue), applied
by ``@thesis_figure`` so the figures look the same in a notebook, a script or a training run.

Labels are Portuguese by default (the thesis language); set ``LANG = "en"`` or pass
``lang="en"`` for English.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from engine.common.style import (CATEGORICAL, CLASS_COLORS, DPI, FAMILY_COLORS, FONT_PT, FULL_WIDTH,
                                 HALF_WIDTH, INK, INK_2, INK_3, REF_LS, SMALL_PT, fmt_num,
                                 thesis_figure)

__all__ = [
    "DPI", "LANG", "COLORS", "CLASS_LABELS",
    "fig_loss_val_auc", "fig_roc", "fig_score_hist", "fig_params",
    "fig_sweep", "fig_grouped_bar", "fig_paired", "standard_figures",
    "t", "save_tcc_figure", "assert_clean",
]

#: Default language for figure labels: "pt" (thesis) or "en".
LANG = "pt"

# The house palette (engine.common.style): class colours for the two X-ray classes, the QSVDD family
# blue for AUC curves, a neutral gray for the loss.
COLORS = {"normal": CLASS_COLORS["anomaly"], "pneumonia": CLASS_COLORS["target"]}
COLOR_LOSS = FAMILY_COLORS["classical"]
COLOR_AUC = FAMILY_COLORS["qsvdd"]

_LABELS = {
    "iteration":     {"pt": "Iteração",                       "en": "Iteration"},
    "svdd_loss":     {"pt": "Custo SVDD",                     "en": "SVDD loss"},
    "val_auc":       {"pt": "AUC de validação",               "en": "Validation AUC"},
    "best_val":      {"pt": "melhor AUC val. {auc}\n@ passo {step}",
                      "en": "best val AUC {auc}\n@ step {step}"},
    "loss_title":    {"pt": "O custo cai, a AUC não (latent_dim={d})",
                      "en": "Loss falls, AUC does not (latent_dim={d})"},
    "fpr":           {"pt": "Taxa de falsos positivos",       "en": "False positive rate"},
    "tpr":           {"pt": "Taxa de verdadeiros positivos",  "en": "True positive rate"},
    "roc_title":     {"pt": "Curva ROC — QSVDD (PneumoniaMNIST)",
                      "en": "ROC curve — QSVDD (PneumoniaMNIST)"},
    "chance":        {"pt": "acaso",                          "en": "chance"},
    "score":         {"pt": "Escore de anomalia (distância quadrática ao centro)",
                      "en": "Anomaly score (squared distance to centre)"},
    "density":       {"pt": "Densidade",                      "en": "Density"},
    "hist_title":    {"pt": "Distribuição dos escores por classe verdadeira",
                      "en": "Score distributions by true class"},
    "param_index":   {"pt": "Índice do parâmetro",            "en": "Parameter index"},
    "param_value":   {"pt": "Valor",                          "en": "Value"},
    "param_title":   {"pt": "Parâmetros treinados por bloco convolucional",
                      "en": "Trained parameters by convolutional block"},
    "conv":          {"pt": "conv",                           "en": "conv"},
    "auc":           {"pt": "AUC",                            "en": "AUC"},
    # sweep axes / titles
    "x_latent_dim":  {"pt": "Dimensão do espaço latente",     "en": "Latent space dimension"},
    "x_train_size":  {"pt": "Nº de imagens de treino (classe alvo)",
                      "en": "Number of training images (target class)"},
    "x_noise":       {"pt": "Prob. de despolarização por qubit, por camada de ruído",
                      "en": "Depolarizing probability per qubit, per noise layer"},
    "t_latent_dim":  {"pt": "QSVDD: AUC vs. dimensão latente",
                      "en": "QSVDD: AUC vs. latent dimension"},
    "t_train_size":  {"pt": "Eficiência amostral do QSVDD",
                      "en": "QSVDD data efficiency"},
    "t_noise":       {"pt": "Robustez do QSVDD a ruído despolarizante",
                      "en": "QSVDD robustness to depolarizing noise"},
    "t_grouped":     {"pt": "QSVDD vs. DSVDD clássico — PneumoniaMNIST",
                      "en": "QSVDD vs. classical DSVDD — PneumoniaMNIST"},
    "seed":          {"pt": "semente",                        "en": "seed"},
    "paired_mean":   {"pt": "média: {a} → {b}",               "en": "mean: {a} → {b}"},
    "t_center":      {"pt": "Centro orientado a dados vs. c = 0",
                      "en": "Data-driven centre vs. c = 0"},
    "t_paired":      {"pt": "Comparação pareada por semente", "en": "Paired comparison by seed"},
    "hw_ref":        {"pt": "QML supervisionado em hardware real (~0,82)",
                      "en": "supervised QML on real hardware (~0.82)"},
}

#: Axis-label / title key pairs for each kind of sweep accepted by :func:`fig_sweep`.
_SWEEP_KINDS = {
    "latent_dim": ("x_latent_dim", "t_latent_dim"),
    "train_size": ("x_train_size", "t_train_size"),
    "noise":      ("x_noise", "t_noise"),
}

#: Ground-truth class names.  PneumoniaMNIST labels 0 = normal, 1 = pneumonia, and the
#: one-class setup trains on pneumonia, so `y_anomaly == 1` is the true-NORMAL class.
CLASS_LABELS = {
    "target":  {"pt": "Pneumonia (classe alvo)", "en": "Pneumonia (target class)"},
    "anomaly": {"pt": "Normal (anomalia)",       "en": "Normal (anomaly)"},
}


def _t(key: str, lang: str | None = None, **fmt) -> str:
    text = _LABELS[key][lang or LANG]
    return text.format(**fmt) if fmt else text


#: Public name for label lookup, for notebooks that build their own figures.
t = _t


def save_tcc_figure(fig, name: str, formats=("png", "pdf"), dpi: int = DPI, out_dir=None,
                    tight: bool = True):
    """Save a thesis figure as ``<out_dir>/<name>.<ext>`` (default results/figures/tcc).

    tight=True: same dpi / bbox convention as the per-run figures (the file size depends on the
    content). tight=False: the file is exactly the figure size (for LaTeX, included unscaled);
    the PNG pixel size and the PDF MediaBox are checked against it. PDF for LaTeX, PNG for
    inspection.
    """
    from pathlib import Path

    from engine.paths import TCC_FIGURES_DIR

    out = Path(out_dir) if out_dir is not None else TCC_FIGURES_DIR
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in formats:
        path = out / f"{name}.{ext}"
        if tight:
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
        else:
            fig.savefig(path, dpi=dpi, bbox_inches=None, pad_inches=0)
            _check_size(path, fig, dpi)
        paths.append(path)
    return paths


def _check_size(path, fig, dpi):
    """Raise unless the saved file has exactly the figure size (PNG: pixels at dpi; PDF: the
    MediaBox in points)."""
    import re

    w, h = fig.get_size_inches()
    if path.suffix == ".png":
        from PIL import Image

        got, want = Image.open(path).size, (round(w * dpi), round(h * dpi))
        ok = all(abs(g - x) <= 1 for g, x in zip(got, want))
    elif path.suffix == ".pdf":
        m = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]",
                      path.read_bytes())
        got, want = tuple(float(v) for v in m.groups()[2:]), (w * 72, h * 72)
        ok = all(abs(g - x) < 0.05 for g, x in zip(got, want))
    else:
        return
    if not ok:
        raise ValueError(f"{path.name}: saved size {got} differs from the figure size {want}")


_PANEL_LETTER = r"^\([a-z]\)( \dqb)?$"          # "(a)" or, for a one-register panel, "(a) 8qb"


def assert_clean(fig, allow_gate_text: bool = False, max_legends: int = 1) -> None:
    """Raise if a thesis figure carries text that belongs in the LaTeX caption.

    Allowed inside the image: axis labels, tick labels, panel letters "(a)", "(b)", ... (or
    "(a) 8qb" for a one-register panel) as axes titles, and at most ``max_legends`` legend. Not allowed: a suptitle, figure texts
    (``fig.text``), any other axes title, and texts or annotations inside an axes, unless
    ``allow_gate_text`` (the gate glyphs of a circuit diagram).
    """
    import re

    problems = []
    sup = getattr(fig, "_suptitle", None)
    if sup is not None and sup.get_text().strip():
        problems.append(f"suptitle {sup.get_text()!r}")
    problems += [f"fig.text {t.get_text()!r}" for t in fig.texts if t.get_text().strip()]
    n_legends = len(fig.legends)
    for i, ax in enumerate(fig.axes):
        for loc in ("left", "center", "right"):
            t = ax.get_title(loc).strip()
            if t and not re.match(_PANEL_LETTER, t):
                problems.append(f"axes {i} title {t!r}")
        if not allow_gate_text:
            problems += [f"axes {i} text {t.get_text()!r}" for t in ax.texts if t.get_text().strip()]
        n_legends += ax.get_legend() is not None
    if n_legends > max_legends:
        problems.append(f"{n_legends} legends (at most {max_legends})")
    if problems:
        raise AssertionError("figure not clean for LaTeX: " + "; ".join(problems))


def _clean(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def _num(x, lang=None, d=3):
    """A number written inside a figure: decimal comma in Portuguese, point in English."""
    return fmt_num(x, d) if (lang or LANG) == "pt" else f"{x:.{d}f}"


def _size(w, h, width=FULL_WIDTH):
    """The thesis width with the aspect ratio the figure always had (w x h inches)."""
    return width, width * h / w


# ---------------------------------------------------------------------------
# individual figures
# ---------------------------------------------------------------------------

@thesis_figure
def fig_loss_val_auc(loss_history, val_hist=None, latent_dim=None, lang=None):
    """SVDD loss (left axis) against validation AUC (right axis).

    The loss falls monotonically while validation AUC peaks early and then decays, so
    this figure is the justification for early stopping on validation AUC.
    """
    fig, ax1 = plt.subplots(figsize=_size(7, 4))
    ax1.plot(loss_history, color=COLOR_LOSS, lw=1, label=_t("svdd_loss", lang))
    ax1.set_xlabel(_t("iteration", lang))
    ax1.set_ylabel(_t("svdd_loss", lang), color=COLOR_LOSS)
    ax1.tick_params(axis="y", labelcolor=COLOR_LOSS)
    ax1.spines["top"].set_visible(False)

    if val_hist:
        steps_v, aucs_v = zip(*val_hist)
        ax2 = ax1.twinx()
        ax2.grid(False)
        ax2.plot(steps_v, aucs_v, color=COLOR_AUC, marker="o", ms=3,
                 label=_t("val_auc", lang))
        best_i = int(np.argmax(aucs_v))
        ax2.axvline(steps_v[best_i], color=COLOR_AUC, ls="--", lw=1)
        late = steps_v[best_i] > steps_v[0] + 2 / 3 * (steps_v[-1] - steps_v[0])   # open towards the plot
        ax2.annotate(_t("best_val", lang, auc=_num(aucs_v[best_i], lang), step=steps_v[best_i]),
                     xy=(steps_v[best_i], aucs_v[best_i]), xytext=(-8 if late else 8, -28),
                     textcoords="offset points", fontsize=FONT_PT, color=COLOR_AUC,
                     ha="right" if late else "left")
        ax2.set_ylabel(_t("val_auc", lang), color=COLOR_AUC)
        ax2.tick_params(axis="y", labelcolor=COLOR_AUC)
        ax2.spines["top"].set_visible(False)

    if latent_dim is not None:
        ax1.set_title(_t("loss_title", lang, d=latent_dim))
    return fig


@thesis_figure
def fig_roc(fpr, tpr, auc, label="QSVDD", lang=None):
    """ROC curve with the AUC in the legend."""
    fig, ax = plt.subplots(figsize=_size(5.5, 4.5, HALF_WIDTH))
    ax.plot(fpr, tpr, lw=2, color=COLOR_AUC, label=f"{label} (AUC={_num(auc, lang)})")
    ax.plot([0, 1], [0, 1], color=INK_2, ls=REF_LS, lw=1, label=_t("chance", lang))
    ax.set_xlabel(_t("fpr", lang))
    ax.set_ylabel(_t("tpr", lang))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(_t("roc_title", lang))
    ax.legend(loc="lower right")
    _clean(ax)
    return fig


@thesis_figure
def fig_score_hist(scores, y_anomaly, bins=40, lang=None):
    """Anomaly-score distributions, one histogram per TRUE class.

    ``y_anomaly == 1`` is the anomaly class, which in this one-class setup is the
    true-normal X-rays; ``y_anomaly == 0`` is the pneumonia target class the model was
    trained on.  Labels here follow ground truth, not the variable naming.
    """
    scores = np.asarray(scores, dtype=float)
    y_anomaly = np.asarray(y_anomaly).ravel()
    lg = lang or LANG

    fig, ax = plt.subplots(figsize=_size(7, 4))
    ax.hist(scores[y_anomaly == 0], bins=bins, alpha=0.6, density=True,
            color=COLORS["pneumonia"], label=CLASS_LABELS["target"][lg])
    ax.hist(scores[y_anomaly == 1], bins=bins, alpha=0.6, density=True,
            color=COLORS["normal"], label=CLASS_LABELS["anomaly"][lg])
    ax.set_xlabel(_t("score", lang))
    ax.set_ylabel(_t("density", lang))
    ax.set_title(_t("hist_title", lang))
    ax.legend()
    _clean(ax)
    return fig


@thesis_figure
def fig_params(params, n_per_layer=15, lang=None):
    """The trained parameter vector, split into its SU(4) convolutional blocks.

    Separators every ``n_per_layer`` entries make the block structure legible -- useful
    because the final block (indices 60:75) is provably inert at latent_dim=15.
    """
    values = np.asarray(params, dtype=float).ravel()
    n_layers = int(np.ceil(len(values) / n_per_layer))
    fig, ax = plt.subplots(figsize=_size(8, 3.5))
    for layer in range(n_layers):
        start, stop = layer * n_per_layer, min((layer + 1) * n_per_layer, len(values))
        ax.bar(range(start, stop), values[start:stop], color=CATEGORICAL[layer % len(CATEGORICAL)],
               label=f"{_t('conv', lang)} {layer + 1}")
        if stop < len(values):
            ax.axvline(stop - 0.5, color=INK_3, lw=0.8, ls=":")
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xlabel(_t("param_index", lang))
    ax.set_ylabel(_t("param_value", lang))
    ax.set_title(_t("param_title", lang))
    ax.legend(ncol=n_layers, fontsize=SMALL_PT, frameon=False)
    _clean(ax)
    return fig


@thesis_figure
def fig_sweep(x, y, kind, hline=None, hline_label=None, title_suffix=None, lang=None):
    """AUC against a swept variable (latent dimension, train-set size, noise level)."""
    if kind not in _SWEEP_KINDS:
        raise ValueError(f"kind must be one of {sorted(_SWEEP_KINDS)}, got {kind!r}")
    xkey, tkey = _SWEEP_KINDS[kind]

    fig, ax = plt.subplots(figsize=_size(6.5, 4))
    ax.plot(list(x), list(y), marker="o", color=COLOR_AUC)
    if hline is not None:
        ax.axhline(hline, color=INK_3, ls=REF_LS, lw=1,
                   label=hline_label or _t("hw_ref", lang))
        ax.legend()
    ax.set_xlabel(_t(xkey, lang))
    ax.set_ylabel(_t("auc", lang))
    title = _t(tkey, lang)
    if title_suffix:
        title = f"{title} ({title_suffix})"
    ax.set_title(title)
    _clean(ax)
    return fig


@thesis_figure
def fig_grouped_bar(x, series, kind="latent_dim", title=None, lang=None):
    """Side-by-side bars per swept value, one group of bars per named series."""
    xkey, _ = _SWEEP_KINDS[kind]
    names = list(series)
    pos = np.arange(len(x))
    width = 0.8 / max(len(names), 1)

    fig, ax = plt.subplots(figsize=_size(7, 4))
    for i, name in enumerate(names):
        offset = (i - (len(names) - 1) / 2) * width
        ax.bar(pos + offset, list(series[name]), width, label=name, color=CATEGORICAL[i % len(CATEGORICAL)])
    ax.set_xticks(pos)
    ax.set_xticklabels([str(v) for v in x])
    ax.set_xlabel(_t(xkey, lang))
    ax.set_ylabel(_t("auc", lang))
    ax.set_title(title or _t("t_grouped", lang))
    # headroom so the legend never sits on top of a bar
    top = max(max(vals) for vals in series.values()) if series else 1.0
    ncol = len(names) if len(names) <= 3 else 3
    rows = -(-len(names) // ncol)
    ax.set_ylim(0, top * (1.2 + 0.08 * rows))
    ax.legend(loc="upper left", ncol=ncol, fontsize=FONT_PT if rows == 1 else SMALL_PT, frameon=False)
    _clean(ax)
    return fig


@thesis_figure
def fig_paired(seeds, a, b, labels, title_suffix=None, hline=None, hline_label=None,
               lang=None):
    """Per-seed slope plot for a paired A/B comparison.

    Each seed is one line from its A value to its B value, so a consistent effect shows
    up as parallel slopes and a noisy one as crossing lines.  The mean of each arm is
    drawn in black on top.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    fig, ax = plt.subplots(figsize=_size(4.5, 4.5, HALF_WIDTH))
    for s, va, vb in zip(seeds, a, b):
        # red = the seed falls from A to B, blue = it rises
        color = CLASS_COLORS["target"] if vb < va else FAMILY_COLORS["qsvdd"]
        ax.plot([0, 1], [va, vb], marker="o", color=color, alpha=0.55, lw=1)
        ax.annotate(str(s), (0, va), xytext=(-12, 0), textcoords="offset points",
                    fontsize=SMALL_PT, color=INK_2, va="center", ha="right")
    ax.plot([0, 1], [a.mean(), b.mean()], marker="s", color=INK, lw=2.2,
            label=_t("paired_mean", lang, a=_num(a.mean(), lang), b=_num(b.mean(), lang)))
    if hline is not None:
        ax.axhline(hline, color=INK_3, ls=REF_LS, lw=1, label=hline_label)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(list(labels))
    ax.set_xlim(-0.35, 1.2)
    ax.set_ylabel(_t("auc", lang))
    title = _t("t_paired", lang)
    if title_suffix:
        title = f"{title} ({title_suffix})"
    ax.set_title(title)
    ax.legend(loc="best", fontsize=SMALL_PT, frameon=False)
    _clean(ax)
    return fig


# ---------------------------------------------------------------------------
# the standard set
# ---------------------------------------------------------------------------

def standard_figures(run, *, loss_history=None, val_hist=None, fpr=None, tpr=None,
                     auc=None, scores=None, y_anomaly=None, params=None,
                     latent_dim=None, label="QSVDD", lang=None, show=False):
    """Build and log every figure the given data supports.

    Anything not supplied is skipped, so an inference-only run (no training) gets the
    ROC and score histogram without a loss curve.  Returns ``{name: figure}``.
    """
    figs = {}
    if loss_history is not None:
        figs["loss_val_auc"] = fig_loss_val_auc(loss_history, val_hist,
                                                latent_dim=latent_dim, lang=lang)
    if fpr is not None and tpr is not None and auc is not None:
        figs["roc"] = fig_roc(fpr, tpr, auc, label=label, lang=lang)
    if scores is not None and y_anomaly is not None:
        figs["score_hist"] = fig_score_hist(scores, y_anomaly, lang=lang)
    if params is not None:
        figs["params"] = fig_params(params, lang=lang)

    for name, fig in figs.items():
        run.log_figure(fig, name)
    if show:
        plt.show()
    else:
        for fig in figs.values():
            plt.close(fig)
    return figs
