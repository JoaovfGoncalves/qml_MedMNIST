import numpy as np
import pandas as pd
import scipy.stats as stats
import os


def calculate_correlations(
    csv_path, proxy_col="validation_loss", target_col="test_auc", alpha=0.05, save_dir=None
):
    """
    Computes and prints Spearman (rank), Pearson (linear), and Kendall (tau)
    correlations between two metrics, returning the calculated values.
    """
    df = pd.read_csv(csv_path)

    # 1. Compute correlations
    spearman_corr, spearman_p = stats.spearmanr(df[proxy_col], df[target_col])
    pearson_corr, pearson_p = stats.pearsonr(df[proxy_col], df[target_col])
    kendall_corr, kendall_p = stats.kendalltau(df[proxy_col], df[target_col])

    # 2. Formatted output
    print("=== CORRELATION STATISTICAL ANALYSIS ===")

    print(f"Spearman (Rank):   {spearman_corr:.4f} (p-value: {spearman_p:.4e})")
    if spearman_p < alpha:
        print(" -> Passed the Spearman test!")
    else:
        print(" -> Did not pass the Spearman test.")

    print(f"\nPearson (Linear):  {pearson_corr:.4f} (p-value: {pearson_p:.4e})")
    if pearson_p < alpha:
        print(" -> Passed the Pearson test!")
    else:
        print(" -> Did not pass the Pearson test.")

    print(f"\nKendall (Tau):     {kendall_corr:.4f} (p-value: {kendall_p:.4e})")
    if kendall_p < alpha:
        print(" -> Passed the Kendall test!")
    else:
        print(" -> Did not pass the Kendall test.")

    print("=========================================\n")

    result = {
        "spearman": {"corr": float(spearman_corr), "p_value": float(spearman_p)},
        "pearson": {"corr": float(pearson_corr), "p_value": float(pearson_p)},
        "kendall": {"corr": float(kendall_corr), "p_value": float(kendall_p)},
    }

    # 3. Optionally save to disk
    if save_dir is not None:
        import json, os

        out_path = os.path.join(save_dir, "correlation_results.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[INFO] Correlation results saved to: {out_path}")

    return result


def calculate_mann_whitney_test(
    csv_path, group_col="group", target_col="test_auc", alpha=0.05, save_dir=None
):
    """
    Computes descriptive metrics and runs the one-sided Mann-Whitney U test
    comparing the Top-50 group against the Random-50 group.
    """
    # 1. Load the data
    df = pd.read_csv(csv_path)

    # 2. Separate metric arrays by group
    # Using .dropna() defensively, in case any trial failed
    top50_auc = df[df[group_col] == "Top-50"][target_col].dropna()
    random50_auc = df[df[group_col] == "Random-50"][target_col].dropna()

    if top50_auc.empty or random50_auc.empty:
        print("Warning: insufficient data for one or both groups (Top-50 / Random-50).")
        return None

    # 3. Simple descriptive metrics
    mean_top = top50_auc.mean()
    median_top = top50_auc.median()
    mean_rnd = random50_auc.mean()
    median_rnd = random50_auc.median()
    gain = mean_top - mean_rnd

    print("=== DESCRIPTIVE METRICS ===")
    print(f"Mean AUC (Top-50):    {mean_top:.4f} (Median: {median_top:.4f})")
    print(f"Mean AUC (Random-50): {mean_rnd:.4f} (Median: {median_rnd:.4f})")
    print(f"Mean Absolute Gain:   {gain:.4f}")
    print("============================\n")

    # 4. Mann-Whitney statistical test
    # Alternative hypothesis ('greater'): is Top-50 GREATER than Random-50?
    stat, p_value = stats.mannwhitneyu(top50_auc, random50_auc, alternative="greater")

    print("=== HYPOTHESIS TEST (MANN-WHITNEY U) ===")
    print(f"U statistic: {stat}")
    print(f"p-value:     {p_value:.4e}")

    if p_value < alpha:
        print(f"\n[SIGNIFICANT]: The difference is STATISTICALLY SIGNIFICANT (p < {alpha}).")
        print("Your method (low loss) finds unambiguously better architectures than random search.")
    else:
        print(
            f"\n[NOT SIGNIFICANT]: The difference did not reach {(1 - alpha) * 100:.0f}% statistical significance."
        )
    if save_dir is not None:
        import json, os

        out_path = os.path.join(save_dir, "pvalue_results.json")
        with open(out_path, "w") as f:
            json.dump(
                {
                    "top50_mean": round(float(mean_top), 6),
                    "top50_median": round(float(median_top), 6),
                    "random50_mean": round(float(mean_rnd), 6),
                    "random50_median": round(float(median_rnd), 6),
                    "absolute_gain": round(float(gain), 6),
                    "u_stat": float(stat),
                    "p_value": float(p_value),
                    "significant": bool(p_value < alpha),
                },
                f,
                indent=2,
            )
        print(f"[INFO] Mann-Whitney results saved to: {out_path}")
    # 5. Return results for programmatic use, if needed
    return {
        "mean_top50": mean_top,
        "mean_random50": mean_rnd,
        "absolute_gain": gain,
        "u_statistic": stat,
        "p_value": p_value,
        "significant": bool(p_value < alpha),
    }


def calculate_robust_mann_whitney(
    csv_path,
    group_col="group",
    target_col="test_auc",
    iterations=1000,
    alpha=0.05,
    seed=None,
    save_dir=None,
):
    """
    Robust (bootstrapped) version of the Mann-Whitney U test.

    Instead of comparing the Top-50 against a single fixed Random-50 draw,
    this repeatedly resamples a fresh random subset (same size as Top-50)
    from the remaining pool and re-runs the test each time. This removes
    the dependency on any single random draw and reports how often the
    result reaches significance across all resamples.

    Parameters
    ----------
    csv_path : str
        Path to the auc_correlation_results.csv file.
    group_col : str
        Column identifying the Top-50 / Random-50 groups.
    target_col : str
        Column containing the AUC values to compare.
    iterations : int
        Number of bootstrap resamples to run.
    alpha : float
        Significance threshold.
    seed : int, optional
        Random seed for reproducibility.
    save_dir : str, optional
        If provided, saves a robust_pvalue_results.json summary to this directory.

    Returns
    -------
    dict with keys: avg_p, median_p, significance_rate, avg_gain, std_gain,
                    iterations, significant_consensus (bool)
    """
    if seed is not None:
        np.random.seed(seed)

    df = pd.read_csv(csv_path)

    # 1. Top-50 is fixed across all iterations
    top50_auc = df[df[group_col] == "Top-50"][target_col].dropna().values

    # 2. Pool of everything else available for random resampling
    pool_random = df[df[group_col] != "Top-50"][target_col].dropna().values

    n_sample = len(top50_auc)

    if len(top50_auc) == 0 or len(pool_random) < n_sample:
        print(
            "Warning: insufficient data to run the robust Mann-Whitney test "
            f"(need >= {n_sample} samples in the random pool, found {len(pool_random)})."
        )
        return None

    u_stats, p_values, gains = [], [], []

    # 3. Bootstrap loop — resample a fresh Random-N each iteration
    for _ in range(iterations):
        rnd_sample = np.random.choice(pool_random, size=n_sample, replace=False)
        stat, p = stats.mannwhitneyu(top50_auc, rnd_sample, alternative="greater")
        u_stats.append(stat)
        p_values.append(p)
        gains.append(np.mean(top50_auc) - np.mean(rnd_sample))

    p_values = np.array(p_values)
    gains = np.array(gains)

    avg_p = float(np.mean(p_values))
    median_p = float(np.median(p_values))
    avg_gain = float(np.mean(gains))
    std_gain = float(np.std(gains))
    significance_rate = float(np.mean(p_values < alpha) * 100)

    print("=== ROBUST ANALYSIS (BOOTSTRAPPED MANN-WHITNEY) ===")
    print(f"Iterations:                  {iterations}")
    print(f"Mean Absolute Gain (Top-N vs Rnd-N): {avg_gain:.4f} (std: {std_gain:.4f})")
    print(f"Mean p-value across iterations:      {avg_p:.4e}")
    print(f"Median p-value:                       {median_p:.4e}")
    print(f"Significance Rate (p < {alpha}):       {significance_rate:.2f}%")

    significant_consensus = significance_rate > 95
    if significant_consensus:
        print("\n[CONCLUSIVE]: The method's superiority is robust and persistent across resamples.")
    else:
        print("\n[WARNING]: Superiority is observed, but shows sampling-dependent variance.")

    print("====================================================\n")

    result = {
        "avg_p": avg_p,
        "median_p": median_p,
        "significance_rate": significance_rate,
        "avg_gain": avg_gain,
        "std_gain": std_gain,
        "iterations": iterations,
        "significant_consensus": significant_consensus,
    }

    # 4. Optionally save to disk
    if save_dir is not None:
        import json

        out_path = os.path.join(save_dir, "robust_pvalue_results.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[INFO] Robust Mann-Whitney results saved to: {out_path}")

    return result


def generate_pruned_space(csv_path, elite_threshold=0.90, cutoff_ratio=0.15):
    """
    cutoff_ratio=0.15 means indices where the probability density is below
    15% of that layer's peak density will be discarded.
    """
    df = pd.read_csv(csv_path)
    df[["layer_0", "layer_1", "layer_2"]] = df["subnet"].str.split("-", expand=True).astype(int)

    # Isolate the elite subset
    df_elite = df[df["test_auc"] >= elite_threshold]

    allowed_indices = []
    x_grid = np.arange(0, 216)  # Full original NAS search space (0 to 215)

    for i in range(3):
        # Extract the indices this layer used among the elite
        layer_data = df_elite[f"layer_{i}"].values

        # Fit a Gaussian KDE to estimate the density
        kde = stats.gaussian_kde(layer_data)
        density = kde(x_grid)

        # Define the cutoff: % of the peak density
        threshold = np.max(density) * cutoff_ratio

        # Keep only indices that survive the cutoff
        valid_idx = x_grid[density > threshold].tolist()
        allowed_indices.append(valid_idx)

        print(f"Layer {i}: {len(valid_idx)} allowed indices (Peak Density: {np.max(density):.4f})")

    # ========================================================
    # Saving the indices
    # ========================================================
    from engine.qas import ASSETS_DIR

    save_dir = str(ASSETS_DIR)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "pruned_space.npy")

    # allow_pickle=True and dtype=object are required since the lists have different lengths
    np.save(save_path, np.array(allowed_indices, dtype=object), allow_pickle=True)
    print(f"\nMatrix saved successfully to: {save_path}")

    print(
        "\nCopy and paste the matrix below into engine/qas/pipeline/supernet.py if you'd rather not load from file:"
    )
    print(f"ALLOWED_INDICES = {allowed_indices}")
