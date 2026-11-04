"""One seed of the pipeline, resumable stage by stage.

Every stage reads its inputs back from the previous stage's files, never from memory, so
a resumed seed and an uninterrupted one see exactly the same inputs.
"""

import json
import os
import sys
import time

import pandas as pd
from scipy import stats

from engine.qas.pipeline.config import PipelineCfg
from engine.qas.pipeline.data import load_data
from engine.qas.pipeline.search import load_ranking, search
from engine.qas.pipeline.select import select
from engine.qas.pipeline.supernet import load_supernet_weights, train_supernet
from engine.qas.pipeline.train import final_train
from engine.qas.pipeline.tune import tune
from engine.qas.pipeline.validate import validate

STAGE_DIRS = ("supernet", "search", "validate", "winner", "tune", "train")


def _redirect_output(log_path: str) -> None:
    """Send this process's stdout/stderr, including C-level writes from TF, to log_path."""
    sys.stdout.flush()
    sys.stderr.flush()
    fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)


def run_seed(cfg_dict: dict, seed: int, out_root: str, redirect: bool = True) -> dict:
    cfg = PipelineCfg.from_dict(cfg_dict).with_seed(seed)
    seed_dir = os.path.join(out_root, f"seed_{seed}")
    d = {name: os.path.join(seed_dir, name) for name in STAGE_DIRS}
    os.makedirs(seed_dir, exist_ok=True)
    if redirect:
        _redirect_output(os.path.join(seed_dir, "log.txt"))
    cfg.to_json(os.path.join(seed_dir, "config.json"))
    if cfg.data.features is not None:  # experiment_data/ is gitignored: record what was read
        from engine.qas.dataset import feature_files_md5

        with open(os.path.join(seed_dir, "data_provenance.json"), "w") as f:
            json.dump({"features": cfg.data.features, "md5": feature_files_md5(cfg.data.features)},
                      f, indent=2)

    timings_path = os.path.join(seed_dir, "timings.json")
    timings = json.load(open(timings_path)) if os.path.exists(timings_path) else {}
    data = None

    def get_data():
        nonlocal data
        if data is None:
            data = load_data(cfg)
        return data

    def stage(name, done_file, fn):
        if os.path.exists(done_file):
            print(f"[stage] {name} skipped (found {done_file})", flush=True)
            return
        print(f"[stage] {name} started", flush=True)
        t0 = time.time()
        fn()
        timings[name] = time.time() - t0
        with open(timings_path, "w") as f:
            json.dump(timings, f, indent=2)
        print(f"[stage] {name} done in {timings[name] / 60:.1f} min", flush=True)

    weights_file = os.path.join(d["supernet"], "supernet_weights.npy")
    stage("supernet", weights_file, lambda: train_supernet(cfg, get_data(), d["supernet"]))

    ranking_file = os.path.join(d["search"], "nas_result_sorted.txt")
    stage(
        "search",
        ranking_file,
        lambda: search(cfg, get_data(), load_supernet_weights(d["supernet"]), d["search"]),
    )

    csv_path = os.path.join(d["validate"], "auc_correlation_results.csv")
    stage(
        "validate",
        csv_path,
        lambda: validate(
            cfg,
            get_data(),
            load_supernet_weights(d["supernet"]),
            load_ranking(d["search"]),
            d["validate"],
        ),
    )

    winner_path = os.path.join(d["winner"], "winner.json")
    stage("select", winner_path, lambda: select(cfg, csv_path, d["winner"]))
    with open(winner_path) as f:
        winner = json.load(f)
    arch = winner["subnet"]

    tune_path = os.path.join(d["tune"], "best_tunning_results.json")
    stage("tune", tune_path, lambda: tune(cfg, get_data(), arch, d["tune"]))
    with open(tune_path) as f:
        tuned = json.load(f)

    records_path = os.path.join(d["train"], "records.txt")
    stage(
        "train",
        records_path,
        lambda: final_train(
            cfg, get_data(), arch, tuned["best_C"], tuned["best_gamma_lambda"], d["train"]
        ),
    )
    with open(records_path) as f:
        records = json.load(f)

    row = summary_row(cfg, csv_path, d["validate"], winner, tuned, records)
    row["timings_s"] = timings
    with open(os.path.join(seed_dir, "seed_summary.json"), "w") as f:
        json.dump(row, f, indent=2)
    print(f"[seed] {seed} finished: arch {arch} | final test AUC {row['final_test_auc']:.4f}", flush=True)
    return row


def summary_row(cfg, csv_path, validate_dir, winner, tuned, records) -> dict:
    df = pd.read_csv(csv_path)
    rho, rho_p = stats.spearmanr(df["validation_loss"], df["test_auc"])
    robust_path = os.path.join(validate_dir, "robust_pvalue_results.json")
    robust = json.load(open(robust_path)) if os.path.exists(robust_path) else {}
    return {
        "seed": cfg.seed,
        "normal_class": cfg.normal_class,
        "n_train": cfg.data.n_train,
        "arch": winner["subnet"],
        "proxy_val_loss": winner["validation_loss"],
        "cnots": winner["cnots"],
        "entanglement": winner["entanglement"],
        "supernet_test_auc": winner.get("test_auc"),
        "best_supernet_test_auc": float(df["test_auc"].max()),
        "n_searched": len(df),
        "spearman_loss_auc": float(rho),
        "spearman_p": float(rho_p),
        "top50_gain": robust.get("avg_gain"),
        "top50_median_p": robust.get("median_p"),
        "best_C": tuned["best_C"],
        "best_gamma": tuned["best_gamma_lambda"],
        "tune_test_auc": tuned["best_test_auc"],
        "final_epochs": len(records["valid_loss"]),
        "final_test_auc": records["test_auc"],
    }
