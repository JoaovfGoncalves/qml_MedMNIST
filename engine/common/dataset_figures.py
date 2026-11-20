"""
Visualizações principais do dataset PneumoniaMNIST.

Cada ``plot_*`` grava a figura em ``out_dir`` e a fecha; com ``out_dir=None`` apenas a
devolve, para exibição num notebook. A linha de comando fica em
``scripts/visualize_pneumonia.py``:

    python scripts/visualize_pneumonia.py --data_dir ~/.medmnist --out_dir ./figs

Saídas geradas:
    01_amostras_aleatorias.png   — 5 imagens aleatórias (Normal e Pneumonia)
    02_distribuicao_classes.png  — contagem por split
    03_histograma_pixels.png     — distribuição de intensidade por classe
    04_pixel_medio.png           — imagem média de cada classe
    05_variancia_pixel.png       — variância pixel-a-pixel por classe
    06_pca_2d.png                — projeção PCA 2D das imagens
    07_tsne_2d.png               — projeção t-SNE 2D
    08_intensidade_media.png     — boxplot de brilho médio por classe/split
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

from engine.common.figures import DPI

# ── opcional: PCA e t-SNE ────────────────────────────────────────────
try:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False
    print("[aviso] scikit-learn não encontrado — PCA e t-SNE serão ignorados.")

# ─────────────────────────────────────────────────────────────────────
# Carregamento
# ─────────────────────────────────────────────────────────────────────

def load_split(data_dir, split):
    npz_path = os.path.join(data_dir, "pneumoniamnist.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"Arquivo não encontrado: {npz_path}\n"
            "Baixe em: https://zenodo.org/records/10519652/files/pneumoniamnist.npz"
        )
    data = np.load(npz_path)
    imgs   = data[f"{split}_images"]          # (N, 28, 28, 1) ou (N, 28, 28)
    labels = data[f"{split}_labels"].squeeze()
    if imgs.ndim == 4:
        imgs = imgs.squeeze(-1)               # (N, 28, 28)
    return imgs, labels


def load_all(data_dir):
    splits = {}
    for s in ("train", "val", "test"):
        try:
            imgs, labels = load_split(data_dir, s)
            splits[s] = (imgs, labels)
            print(f"  {s:5s}: {imgs.shape}  classes únicas: {np.unique(labels)}")
        except Exception as e:
            print(f"  [aviso] split '{s}' não carregado: {e}")
    return splits


# ─────────────────────────────────────────────────────────────────────
# Paleta e helpers
# ─────────────────────────────────────────────────────────────────────

COLORS   = {0: "#2c7bb6", 1: "#d7191c"}
LABELS   = {0: "Normal (0)", 1: "Pneumonia (1)"}
CMAP_IMG = "gray"


def savefig(fig, out_dir, name):
    if out_dir is None:
        return fig
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Salvo: {path}")
    return fig


# ── variante da tese (LaTeX): tamanho final, sem títulos, cor = classe ──
# thesis=True devolve a figura no tamanho em que entra no texto (engine.compare.FULL_WIDTH /
# HALF_WIDTH), sem título nem anotações (o que a figura mostra vai para a legenda do LaTeX) e
# com as cores de classe de engine.compare.CLASS_COLORS (pneumonia = classe alvo, normal =
# anomalia). Só o notebook 03 usa; o padrão (thesis=False) é o comportamento de sempre.
_THESIS_ORDER = (1, 0)          # pneumonia (classe alvo) primeiro, como nas demais figuras


def _thesis_style():
    from engine import compare as CMP
    from engine.common.figures import CLASS_LABELS, LANG

    colors = {1: CMP.CLASS_COLORS["target"], 0: CMP.CLASS_COLORS["anomaly"]}
    labels = {1: CLASS_LABELS["target"][LANG], 0: CLASS_LABELS["anomaly"][LANG]}
    return CMP, colors, labels


def _thesis_samples(imgs, labels, n_per_class, seed):
    CMP, colors, names = _thesis_style()
    rng = np.random.default_rng(seed)
    chosen = {cls: rng.choice(np.where(labels == cls)[0], size=n_per_class, replace=False)
              for cls in [0, 1]}                     # same draw order as the default figure
    fig, axes = plt.subplots(2, n_per_class, figsize=(CMP.FULL_WIDTH, 2 * CMP.FULL_WIDTH / n_per_class + 0.1))
    for row, cls in enumerate(_THESIS_ORDER):
        for col, i in enumerate(chosen[cls]):
            ax = axes[row, col]
            ax.imshow(imgs[i], cmap=CMAP_IMG, vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[row, 0].set_ylabel(names[cls].replace(" (", "\n("), color=colors[cls])
    return fig


def _thesis_mean_images(imgs, labels):
    CMP, colors, names = _thesis_style()
    fig, axes = plt.subplots(1, 2, figsize=(CMP.HALF_WIDTH, 1.5))
    for ax, cls in zip(axes, _THESIS_ORDER):
        im = ax.imshow(imgs[labels == cls].astype(np.float32).mean(axis=0), cmap=CMAP_IMG,
                       vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=list(axes), fraction=0.05, pad=0.03)
    cb.set_label("Intensidade média" if CMP._pt() else "Mean intensity")
    cb.outline.set_visible(False)
    CMP.panel_letters(axes)
    return fig


def _thesis_pixel_histogram(imgs, labels):
    CMP, colors, names = _thesis_style()
    fig, ax = plt.subplots(figsize=(CMP.FULL_WIDTH, 2.3))
    bins = np.linspace(0, 255, 64)
    for cls in _THESIS_ORDER:
        ax.hist(imgs[labels == cls].flatten(), bins=bins, density=True, histtype="stepfilled",
                alpha=0.3, color=colors[cls])
        ax.hist(imgs[labels == cls].flatten(), bins=bins, density=True, histtype="step", lw=1.2,
                color=colors[cls], ls=CMP.CLASS_LS["target" if cls == 1 else "anomaly"], label=names[cls])
    ax.set_xlim(0, 255)
    ax.set_xlabel("Intensidade do pixel (0–255)")
    ax.set_ylabel("Densidade")
    ax.legend(loc="upper left")
    return fig


def _thesis_pca(imgs, labels, n_samples, seed):
    CMP, colors, names = _thesis_style()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(imgs), size=min(n_samples, len(imgs)), replace=False)
    X = imgs[idx].reshape(len(idx), -1).astype(np.float32) / 255.0
    y = labels[idx]
    pca = PCA(n_components=2, random_state=seed)
    Xp = pca.fit_transform(X)
    var = pca.explained_variance_ratio_ * 100
    fig, ax = plt.subplots(figsize=(CMP.HALF_WIDTH, 3.0))
    for cls, mk in zip(_THESIS_ORDER, ("o", "s")):
        m = y == cls
        ax.scatter(Xp[m, 0], Xp[m, 1], color=colors[cls], marker=mk, alpha=0.45, s=5, linewidths=0,
                   label=names[cls])
    ax.set_xlabel(f"CP1 ({var[0]:.1f} %)".replace(".", ","))
    ax.set_ylabel(f"CP2 ({var[1]:.1f} %)".replace(".", ","))
    ax.grid(False)
    fig.legend(loc="outside upper center", ncol=1, markerscale=2, handletextpad=0.2)
    return fig


# ─────────────────────────────────────────────────────────────────────
# 1. Amostras aleatórias
# ─────────────────────────────────────────────────────────────────────

def plot_random_samples(imgs, labels, out_dir=None, n_per_class=5, seed=42, thesis=False):
    if thesis:
        return _thesis_samples(imgs, labels, n_per_class, seed)
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, n_per_class, figsize=(n_per_class * 2.2, 5))
    fig.suptitle("Amostras — PneumoniaMNIST", fontsize=13, y=1.01)

    for row, cls in enumerate([0, 1]):
        idx = np.where(labels == cls)[0]
        chosen = rng.choice(idx, size=n_per_class, replace=False)
        for col, i in enumerate(chosen):
            ax = axes[row, col]
            ax.imshow(imgs[i], cmap=CMAP_IMG, vmin=0, vmax=255)
            ax.axis("off")
            if col == 0:
                ax.set_title(LABELS[cls], fontsize=9, color=COLORS[cls],
                             fontweight="bold", loc="left", pad=4)

    plt.tight_layout()
    return savefig(fig, out_dir, "01_amostras_aleatorias.png")


# ─────────────────────────────────────────────────────────────────────
# 2. Distribuição de classes por split
# ─────────────────────────────────────────────────────────────────────

def plot_class_distribution(splits, out_dir=None):
    split_names = list(splits.keys())
    counts = {cls: [] for cls in [0, 1]}
    totals = []

    for s in split_names:
        _, labels = splits[s]
        for cls in [0, 1]:
            counts[cls].append((labels == cls).sum())
        totals.append(len(labels))

    x = np.arange(len(split_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.5))
    b0 = ax.bar(x - width/2, counts[0], width, label=LABELS[0], color=COLORS[0], alpha=0.85)
    b1 = ax.bar(x + width/2, counts[1], width, label=LABELS[1], color=COLORS[1], alpha=0.85)

    for bar in list(b0) + list(b1):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 15, str(int(h)),
                ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in split_names])
    ax.set_ylabel("Número de amostras")
    ax.set_title("Distribuição de classes por split")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return savefig(fig, out_dir, "02_distribuicao_classes.png")


# ─────────────────────────────────────────────────────────────────────
# 3. Histograma de intensidade de pixels por classe
# ─────────────────────────────────────────────────────────────────────

def plot_pixel_histogram(imgs, labels, out_dir=None, thesis=False):
    if thesis:
        return _thesis_pixel_histogram(imgs, labels)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 255, 64)

    for cls in [0, 1]:
        pixels = imgs[labels == cls].flatten()
        ax.hist(pixels, bins=bins, alpha=0.55, density=True,
                color=COLORS[cls], label=LABELS[cls])

    ax.set_xlabel("Intensidade do pixel")
    ax.set_ylabel("Densidade")
    ax.set_title("Distribuição de intensidade de pixels por classe")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return savefig(fig, out_dir, "03_histograma_pixels.png")


# ─────────────────────────────────────────────────────────────────────
# 4. Imagem média por classe
# ─────────────────────────────────────────────────────────────────────

def plot_mean_images(imgs, labels, out_dir=None, thesis=False):
    if thesis:
        return _thesis_mean_images(imgs, labels)
    fig, axes = plt.subplots(1, 2, figsize=(6, 3.5))
    fig.suptitle("Imagem média por classe", fontsize=12)

    for ax, cls in zip(axes, [0, 1]):
        mean_img = imgs[labels == cls].astype(np.float32).mean(axis=0)
        im = ax.imshow(mean_img, cmap=CMAP_IMG, vmin=0, vmax=255)
        ax.set_title(LABELS[cls], color=COLORS[cls], fontweight="bold")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    return savefig(fig, out_dir, "04_pixel_medio.png")


# ─────────────────────────────────────────────────────────────────────
# 5. Variância pixel-a-pixel por classe
# ─────────────────────────────────────────────────────────────────────

def plot_pixel_variance(imgs, labels, out_dir=None):
    fig, axes = plt.subplots(1, 2, figsize=(6, 3.5))
    fig.suptitle("Variância pixel-a-pixel por classe", fontsize=12)

    for ax, cls in zip(axes, [0, 1]):
        var_img = imgs[labels == cls].astype(np.float32).var(axis=0)
        im = ax.imshow(var_img, cmap="hot")
        ax.set_title(LABELS[cls], color=COLORS[cls], fontweight="bold")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    return savefig(fig, out_dir, "05_variancia_pixel.png")


# ─────────────────────────────────────────────────────────────────────
# 6. PCA 2D
# ─────────────────────────────────────────────────────────────────────

def plot_pca(imgs, labels, out_dir=None, n_samples=800, seed=42, thesis=False):
    if not SKLEARN_OK:
        return
    if thesis:
        return _thesis_pca(imgs, labels, n_samples, seed)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(imgs), size=min(n_samples, len(imgs)), replace=False)
    X = imgs[idx].reshape(len(idx), -1).astype(np.float32) / 255.0
    y = labels[idx]

    pca  = PCA(n_components=2, random_state=seed)
    Xp   = pca.fit_transform(X)
    var  = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for cls in [0, 1]:
        m = y == cls
        ax.scatter(Xp[m, 0], Xp[m, 1], c=COLORS[cls], label=LABELS[cls],
                   alpha=0.45, s=12, linewidths=0)

    ax.set_xlabel(f"PC1 ({var[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f}%)")
    ax.set_title("PCA 2D — PneumoniaMNIST")
    ax.legend(markerscale=2)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return savefig(fig, out_dir, "06_pca_2d.png")


# ─────────────────────────────────────────────────────────────────────
# 7. t-SNE 2D
# ─────────────────────────────────────────────────────────────────────

def plot_tsne(imgs, labels, out_dir=None, n_samples=500, seed=42):
    if not SKLEARN_OK:
        return
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(imgs), size=min(n_samples, len(imgs)), replace=False)
    X = imgs[idx].reshape(len(idx), -1).astype(np.float32) / 255.0
    y = labels[idx]

    print("  Calculando t-SNE (pode demorar ~30s)...")
    Xt = TSNE(n_components=2, random_state=seed, perplexity=30,
              max_iter=500, init="pca").fit_transform(X)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for cls in [0, 1]:
        m = y == cls
        ax.scatter(Xt[m, 0], Xt[m, 1], c=COLORS[cls], label=LABELS[cls],
                   alpha=0.5, s=12, linewidths=0)

    ax.set_title("t-SNE 2D — PneumoniaMNIST")
    ax.legend(markerscale=2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    plt.tight_layout()
    return savefig(fig, out_dir, "07_tsne_2d.png")


# ─────────────────────────────────────────────────────────────────────
# 8. Boxplot de brilho médio por classe e split
# ─────────────────────────────────────────────────────────────────────

def plot_mean_brightness(splits, out_dir=None):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    positions, tick_pos, tick_labels, legend_patches = [], [], [], []

    base = 0
    gap_between_splits = 1.5
    gap_within = 0.7

    for s_i, (split, (imgs, labels)) in enumerate(splits.items()):
        for c_i, cls in enumerate([0, 1]):
            brightness = imgs[labels == cls].reshape(
                (labels == cls).sum(), -1).mean(axis=1)
            pos = base + c_i * gap_within
            bp = ax.boxplot(brightness, positions=[pos], widths=0.5,
                            patch_artist=True, notch=True,
                            medianprops=dict(color="black", linewidth=1.5),
                            boxprops=dict(facecolor=COLORS[cls], alpha=0.7),
                            flierprops=dict(marker=".", markersize=2,
                                            alpha=0.3, color=COLORS[cls]),
                            whiskerprops=dict(linewidth=1),
                            capprops=dict(linewidth=1))
            positions.append(pos)

        tick_pos.append(base + gap_within / 2)
        tick_labels.append(split.capitalize())
        base += gap_within + gap_between_splits

    for cls in [0, 1]:
        legend_patches.append(Patch(facecolor=COLORS[cls],
                                    alpha=0.7, label=LABELS[cls]))

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels)
    ax.set_ylabel("Intensidade média de pixel")
    ax.set_title("Brilho médio por classe e split")
    ax.legend(handles=legend_patches)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return savefig(fig, out_dir, "08_intensidade_media.png")
