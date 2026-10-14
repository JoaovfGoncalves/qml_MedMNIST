"""Side-by-side helpers for the QSVDD (fixed QCNN) and QAS (searched ansatz) pipelines.

Used by notebooks/03_comparacoes_figuras.ipynb. Labels follow engine.common.figures.LANG.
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


def qsvdd_resources(latent_dim=9):
    """Gate count, CNOTs and depth of the QSVDD QCNN (AmplitudeEmbedding counted as 1 gate)."""
    from engine.qsvdd.circuit import qcnn_qnode
    from engine.qsvdd.config import N_PARAMS, N_QUBITS

    res = _resources(qcnn_qnode, np.ones(2 ** N_QUBITS) / 2 ** (N_QUBITS / 2), np.zeros(N_PARAMS),
                     latent_dim)
    return dict(model="QSVDD (QCNN)", arch="SU(4) QCNN", n_params=N_PARAMS,
                readout=latent_dim, **res)


def qas_resources(arch, n_qubits=8, n_layers=2):
    """The same counts for a searched architecture string such as "37-200"."""
    from engine.qas.model import CircuitModel

    model = CircuitModel(qml.device("default.qubit", wires=n_qubits), n_qubits, 1, n_layers, arch)
    res = _resources(model._qnode, np.ones(2 ** n_qubits) / 2 ** (n_qubits / 2),
                     np.zeros((n_layers, n_qubits)), n_qubits=n_qubits, n_encode_layers=1,
                     n_layers=n_layers, arch=tuple(model.arch))
    return dict(model="QAS", arch=arch, n_params=n_layers * n_qubits, readout=n_qubits, **res)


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
