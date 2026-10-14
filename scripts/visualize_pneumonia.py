"""
Visualizações principais do dataset PneumoniaMNIST (linha de comando).

Uso:
    python scripts/visualize_pneumonia.py --data_dir ~/.medmnist --out_dir ./figs_pneumonia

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

import matplotlib

matplotlib.use("Agg")  # headless; set here, not in the library, so notebooks keep inline plots

from engine.common.dataset_figures import (  # noqa: E402
    load_all,
    plot_class_distribution,
    plot_mean_brightness,
    plot_mean_images,
    plot_pca,
    plot_pixel_histogram,
    plot_pixel_variance,
    plot_random_samples,
    plot_tsne,
)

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
