#!/usr/bin/env python3
"""Record pre-tracking results in the run registry as explicitly-unbacked rows.

The headline numbers of this project were produced before `engine/common/tracking.py` existed,
by runs whose artifacts were never saved.  They are documented in the project notes and
quoted in the write-up, but nothing on disk backs them up.

This script writes them into `results/runs/index.csv` with ``status="legacy"`` and a
``provenance`` column saying so, and nothing else.  The point is bookkeeping honesty:
the numbers stay visible next to the real runs, while being impossible to mistake for
reproducible evidence.  When a legacy result matters to the thesis, re-run it under the
logger and cite the resulting ``finished`` row instead.

Idempotent: re-running replaces the legacy rows rather than duplicating them.

    python scripts/backfill_legacy.py [--dry-run]
"""

from __future__ import annotations

import argparse

from engine.common import tracking as xlog

PROVENANCE = "project notes (CLAUDE.md prose); artifacts not retained"

#: (name, question, notes, config fields, metric fields)
LEGACY_ROWS = [
    # --- QSVDD, the headline protocol -------------------------------------
    ("qsvdd-best-val-selected", "Q1",
     "Best recorded QSVDD run: early-stopped on validation AUC, selected on val over a "
     "declared budget of 5 seeds x latent_dim in {9, 15}. The number quoted in the text.",
     dict(model="qsvdd", latent_dim=9, seed=1, steps=500,
          model_selection="best validation AUC (early stopping)",
          use_data_driven_center=True),
     dict(test_auc=0.8756)),

    ("qsvdd-multiseed", "Q1",
     "Mean +/- std over the 5 seeds at latent_dim=9, early stopping on validation AUC.",
     dict(model="qsvdd", latent_dim=9, steps=500, n_seeds=5,
          model_selection="best validation AUC (early stopping)"),
     dict(test_auc_mean=0.8117, test_auc_std=0.0341)),

    ("qsvdd-multiseed-d15", "Q2",
     "latent_dim=15 does not beat 9, reproducing the paper's own finding. Note that "
     "conv_layer_3 is provably inert at d=15: the model has 60 effective parameters, "
     "not 75 (randomizing params[60:75] changes every test score by 1.1e-16).",
     dict(model="qsvdd", latent_dim=15, steps=500, n_seeds=5,
          model_selection="best validation AUC (early stopping)",
          effective_n_params=60),
     dict(test_auc_mean=0.799, test_auc_std=0.030)),

    ("qsvdd-no-early-stopping", "Q1",
     "Same protocol run to an arbitrary step 500 with no early stopping. The ~+0.024 "
     "mean difference against qsvdd-multiseed is the single biggest lever in the study.",
     dict(model="qsvdd", latent_dim=9, steps=500, n_seeds=5,
          model_selection="final step (no early stopping)"),
     dict(test_auc_mean=0.797, test_auc_std=0.031)),

    ("qsvdd-untrained-control", "Q1",
     "UNTRAINED random parameters, 20 seeds. This, not 0.5, is the bar any trained "
     "QSVDD result has to clear.",
     dict(model="qsvdd", latent_dim=9, steps=0, n_seeds=20, trained=False),
     dict(test_auc_mean=0.754, test_auc_std=0.043)),

    # --- alternative scoring rule (same loss, no retraining) ---------------
    ("qsvdd-mahalanobis-d9", "Q1",
     "Scoring-rule variant, NOT a training change: Ledoit-Wolf covariance fitted on the "
     "training target class, scored by Mahalanobis distance instead of ||z-c||^2. "
     "Untrained params, 10 seeds. Euclidean baseline was 0.748 +/- 0.045.",
     dict(model="qsvdd", latent_dim=9, n_seeds=10, trained=False,
          scoring="mahalanobis (Ledoit-Wolf)"),
     dict(test_auc_mean=0.776, test_auc_std=0.023)),

    ("qsvdd-mahalanobis-d15", "Q1",
     "Same Mahalanobis rescoring at latent_dim=15; Euclidean baseline was "
     "0.769 +/- 0.034. Adds ~+0.03 and cuts seed variance ~3x, with no retraining.",
     dict(model="qsvdd", latent_dim=15, n_seeds=10, trained=False,
          scoring="mahalanobis (Ledoit-Wolf)"),
     dict(test_auc_mean=0.801, test_auc_std=0.011)),

    # --- classical one-class baselines (QSVDD's real competition) ---------
    ("baseline-sobel", "Q1",
     "Sobel gradient energy: a single scalar on the 28x28 image, no training, no labels. "
     "The strongest unsupervised baseline and the one hardest to beat.",
     dict(model="sobel-gradient-energy", uses_labels=False), dict(test_auc=0.914)),
    ("baseline-ocsvm", "Q1", "OC-SVM (RBF) on the 256 amplitudes.",
     dict(model="oc-svm-rbf", uses_labels=False), dict(test_auc=0.831)),
    ("baseline-class-mean", "Q1", "Distance to the class-mean amplitude vector.",
     dict(model="class-mean-distance", uses_labels=False), dict(test_auc=0.828)),
    ("baseline-pca-mahalanobis", "Q1",
     "PCA-32 Mahalanobis / GMM / PCA-9 reconstruction all land in 0.808-0.809.",
     dict(model="pca32-mahalanobis", uses_labels=False), dict(test_auc=0.809)),
    ("baseline-pca9-recon", "Q1",
     "PCA-9 reconstruction error. Compressing to 9 dimensions is not the bottleneck.",
     dict(model="pca9-reconstruction", latent_dim=9, uses_labels=False),
     dict(test_auc=0.808)),
    ("baseline-knn", "Q1", "kNN distance, k=20, on the 256 amplitudes.",
     dict(model="knn-distance", k=20, uses_labels=False), dict(test_auc=0.802)),

    # --- supervised ceilings ----------------------------------------------
    ("ceiling-random-forest", "Q1",
     "SUPERVISED: random forest on the 256 amplitudes. Bounds what any model could "
     "extract from this feature map.",
     dict(model="random-forest", uses_labels=True), dict(test_auc=0.945)),
    ("ceiling-logistic-regression", "Q1",
     "SUPERVISED: logistic regression on the 256 amplitudes.",
     dict(model="logistic-regression", uses_labels=True), dict(test_auc=0.917)),

    # --- structural ceiling -----------------------------------------------
    ("structural-ceiling", "Q2",
     "Greedy forward selection of residual-covariance eigen-directions (selected on val, "
     "reported on test): the best AUC any rank-<=d PSD quadratic form can reach. "
     "rank 3 = 0.854, rank 6 = 0.859, rank 9 = 0.863, rank 15 = 0.865. So latent_dim=9 "
     "is not the bottleneck and 0.8756 already sits at that ceiling; the feature map, "
     "not the ansatz, sets the limit.",
     dict(model="rank-limited-quadratic-form", latent_dim=9,
          rank3_auc=0.854, rank6_auc=0.859, rank15_auc=0.865),
     dict(test_auc=0.863)),

    # --- published reference points ---------------------------------------
    ("ref-resnet18-28px", "Q5",
     "MedMNIST paper ResNet-18 @ 28px, supervised. Reproduced locally in "
     "classical_analysis.ipynb.",
     dict(model="resnet18-28", uses_labels=True, source="MedMNIST paper"),
     dict(test_auc=0.944)),
    ("ref-resnet50-224px", "Q5",
     "MedMNIST paper ResNet-50 @ 224px, supervised: the best published number on this "
     "dataset.",
     dict(model="resnet50-224", uses_labels=True, source="MedMNIST paper"),
     dict(test_auc=0.962)),
    ("ref-supervised-qml-hardware", "Q4",
     "Supervised QML on real IBM hardware with error mitigation, from the literature. "
     "Used as the reference line in the Q4 noise plot.",
     dict(model="supervised-qml-hardware", uses_labels=True, source="literature"),
     dict(test_auc=0.82)),
]


def build_rows():
    rows = []
    for name, question, notes, config, metrics in LEGACY_ROWS:
        row = {
            "run_id": f"legacy_{name}",
            "timestamp": "",
            "name": name,
            "question": question,
            "status": "legacy",
            "duration_s": None,
            "git_sha": None,
            "git_dirty": None,
            "tags": "legacy",
            "notes": notes,
            "parent_run": None,
            "provenance": PROVENANCE,
        }
        row.update({f"cfg.{k}": v for k, v in
                    dict(dataset="pneumoniamnist", target_class="pneumonia",
                         anomaly_class="normal", **config).items()})
        row.update({f"m.{k}": v for k, v in metrics.items()})
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would be written and exit")
    args = ap.parse_args()

    rows = build_rows()
    if args.dry_run:
        for row in rows:
            metrics = {k[2:]: v for k, v in row.items() if k.startswith("m.")}
            print(f"{row['run_id']:<40} {row['question']:<4} {metrics}")
        print(f"\n{len(rows)} legacy rows (dry run, nothing written)")
        return

    import pandas as pd

    # Drop any previous legacy rows so re-running does not duplicate them.
    if xlog.INDEX_PATH.exists():
        existing = pd.read_csv(xlog.INDEX_PATH)
        kept = existing[existing.get("status") != "legacy"] if "status" in existing else existing
        if len(kept) != len(existing):
            print(f"replacing {len(existing) - len(kept)} existing legacy row(s)")
        xlog.INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        if len(kept):
            kept.to_csv(xlog.INDEX_PATH, index=False)
        else:
            xlog.INDEX_PATH.unlink()

    for row in rows:
        xlog.append_index_row(row)

    print(f"wrote {len(rows)} legacy rows to {xlog.INDEX_PATH}")
    print("These carry status='legacy' and have NO artifacts behind them.")
    print("Re-run anything you intend to cite, and cite the 'finished' row instead.")


if __name__ == "__main__":
    main()
