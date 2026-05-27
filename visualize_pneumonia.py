"""
visualize_pneumonia.py
======================
Visualizações principais do dataset PneumoniaMNIST.

Uso:
    python visualize_pneumonia.py --data_dir ~/.medmnist --out_dir ./figs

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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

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
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Salvo: {path}")


# ─────────────────────────────────────────────────────────────────────
# 1. Amostras aleatórias
# ─────────────────────────────────────────────────────────────────────

def plot_random_samples(imgs, labels, out_dir, n_per_class=5, seed=42):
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
    savefig(fig, out_dir, "01_amostras_aleatorias.png")


# ─────────────────────────────────────────────────────────────────────
# 2. Distribuição de classes por split
# ─────────────────────────────────────────────────────────────────────

def plot_class_distribution(splits, out_dir):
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
    savefig(fig, out_dir, "02_distribuicao_classes.png")


# ─────────────────────────────────────────────────────────────────────
# 3. Histograma de intensidade de pixels por classe
# ─────────────────────────────────────────────────────────────────────

def plot_pixel_histogram(imgs, labels, out_dir):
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
    savefig(fig, out_dir, "03_histograma_pixels.png")


# ─────────────────────────────────────────────────────────────────────
# 4. Imagem média por classe
# ─────────────────────────────────────────────────────────────────────

def plot_mean_images(imgs, labels, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(6, 3.5))
    fig.suptitle("Imagem média por classe", fontsize=12)

    for ax, cls in zip(axes, [0, 1]):
        mean_img = imgs[labels == cls].astype(np.float32).mean(axis=0)
        im = ax.imshow(mean_img, cmap=CMAP_IMG, vmin=0, vmax=255)
        ax.set_title(LABELS[cls], color=COLORS[cls], fontweight="bold")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    savefig(fig, out_dir, "04_pixel_medio.png")


# ─────────────────────────────────────────────────────────────────────
# 5. Variância pixel-a-pixel por classe
# ─────────────────────────────────────────────────────────────────────

def plot_pixel_variance(imgs, labels, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(6, 3.5))
    fig.suptitle("Variância pixel-a-pixel por classe", fontsize=12)

    for ax, cls in zip(axes, [0, 1]):
        var_img = imgs[labels == cls].astype(np.float32).var(axis=0)
        im = ax.imshow(var_img, cmap="hot")
        ax.set_title(LABELS[cls], color=COLORS[cls], fontweight="bold")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    savefig(fig, out_dir, "05_variancia_pixel.png")


# ─────────────────────────────────────────────────────────────────────
# 6. PCA 2D
# ─────────────────────────────────────────────────────────────────────

def plot_pca(imgs, labels, out_dir, n_samples=800, seed=42):
    if not SKLEARN_OK:
        return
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
    savefig(fig, out_dir, "06_pca_2d.png")


# ─────────────────────────────────────────────────────────────────────
# 7. t-SNE 2D
# ─────────────────────────────────────────────────────────────────────

def plot_tsne(imgs, labels, out_dir, n_samples=500, seed=42):
    if not SKLEARN_OK:
        return
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(imgs), size=min(n_samples, len(imgs)), replace=False)
    X = imgs[idx].reshape(len(idx), -1).astype(np.float32) / 255.0
    y = labels[idx]

    print("  Calculando t-SNE (pode demorar ~30s)...")
    Xt = TSNE(n_components=2, random_state=seed, perplexity=30,
              n_iter=500, init="pca").fit_transform(X)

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
    savefig(fig, out_dir, "07_tsne_2d.png")


# ─────────────────────────────────────────────────────────────────────
# 8. Boxplot de brilho médio por classe e split
# ─────────────────────────────────────────────────────────────────────

def plot_mean_brightness(splits, out_dir):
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
    savefig(fig, out_dir, "08_intensidade_media.png")


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Visualizações PneumoniaMNIST")
    parser.add_argument("--data_dir", default=os.path.expanduser("~/.medmnist"),
                        help="Pasta com pneumoniamnist.npz")
    parser.add_argument("--out_dir",  default="./figs_pneumonia",
                        help="Pasta de saída das figuras")
    parser.add_argument("--skip_tsne", action="store_true",
                        help="Pular t-SNE (lento)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("\n[1] Carregando dados...")
    splits = load_all(args.data_dir)
    if not splits:
        print("Nenhum split carregado. Verifique --data_dir.")
        return

    # Usa treino como base para análises por imagem
    imgs_tr, labels_tr = splits["train"]

    print("\n[2] Gerando figuras...")
    plot_random_samples(imgs_tr, labels_tr, args.out_dir)
    plot_class_distribution(splits, args.out_dir)
    plot_pixel_histogram(imgs_tr, labels_tr, args.out_dir)
    plot_mean_images(imgs_tr, labels_tr, args.out_dir)
    plot_pixel_variance(imgs_tr, labels_tr, args.out_dir)
    plot_pca(imgs_tr, labels_tr, args.out_dir)
    if not args.skip_tsne:
        plot_tsne(imgs_tr, labels_tr, args.out_dir)
    plot_mean_brightness(splits, args.out_dir)

    print(f"\nTodas as figuras salvas em: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
