"""Run the whole QAS pipeline once per seed and aggregate the results.

Per seed: supernet training -> TPE search -> proxy validation -> Pareto winner ->
C/gamma fine tuning -> final training, each a stage function in pipeline/, all sharing
one PipelineCfg. The winner is picked by validation_loss, never by test_auc, so the
reported AUC is held out.

Seeds run in parallel worker processes, each logging to seed_S/log.txt. Every stage
whose output already exists is skipped, so rerunning with the same --out resumes. New
pipeline folders go to results/qas/ (engine.paths.QAS_RESULTS_DIR) unless --out is given.

Each finished seed is registered in results/runs/index.csv (name "qas-pipeline", question
"QAS") by this main process only, so the workers never write the index; a resumed seed that
is already registered is not added again. --no-register skips this (smoke tests).

    python scripts/run_pipeline.py --seeds 0 1 2 3 4
    python scripts/run_pipeline.py --set data.normal_label=0 --set data.n_train=null
    python scripts/run_pipeline.py --config B1_healthy_full     # a name in engine/qas/configs/
    python scripts/run_pipeline.py --config my_cfg.json
    python scripts/run_pipeline.py --out results/qas/pipeline_rxry_pneumonia_n200-XXX   # resume
"""

import os

# before numpy is imported, here and in the spawned workers, which re-import this module
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "3")

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed


def parse_args():
    parser = argparse.ArgumentParser("QAS multi-seed pipeline")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="PipelineCfg JSON: a path, or the name of a file in engine/qas/configs/",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Config override section.field=value, e.g. supernet.epochs=20 (repeatable)",
    )
    parser.add_argument("--out", type=str, default=None, help="Pipeline folder; reuse one to resume")
    parser.add_argument("--workers", type=int, default=None, help="Parallel seeds (default: all)")
    parser.add_argument(
        "--no-register", action="store_true", help="Do not add finished seeds to results/runs"
    )
    parser.add_argument(
        "--runs-dir", type=str, default=None, help="Registry folder (default: results/runs)"
    )
    return parser.parse_args()


def resolve_config(args):
    from engine.qas.pipeline.config import PipelineCfg, apply_overrides, config_path

    if args.config:
        args.config = config_path(args.config)

    cfg = PipelineCfg.from_json(args.config) if args.config else PipelineCfg()
    cfg = apply_overrides(cfg, args.overrides)

    if args.out and os.path.exists(os.path.join(args.out, "config.json")):
        stored = PipelineCfg.from_json(os.path.join(args.out, "config.json"))
        if (args.config or args.overrides) and stored.to_dict() != cfg.to_dict():
            raise SystemExit(
                f"{args.out}/config.json differs from the requested config; resume without "
                "--config/--set, or use a new --out"
            )
        cfg = stored
    from engine.qas import search_space

    if cfg.gate_set != search_space.GATE_SET:
        raise SystemExit(
            f"Config gate_set '{cfg.gate_set}' does not match search_space.GATE_SET; the block "
            "indices would name different circuits"
        )
    try:  # fail here, not in every worker, if this (gate_set, n_qubits) space is unknown
        search_space.build_space(cfg.n_qubits, cfg.gate_set)
    except ValueError as e:
        raise SystemExit(str(e))
    return cfg


def main():
    args = parse_args()
    cfg = resolve_config(args)

    if args.out is None:
        from engine.qas.launch import claim_out

        args.out = str(claim_out(cfg))   # a new folder, never one another launch is using
    os.makedirs(args.out, exist_ok=True)
    cfg.to_json(os.path.join(args.out, "config.json"))
    print(f"Pipeline folder: {args.out}  (normal class: {cfg.normal_class})", flush=True)

    from engine.qas.pipeline.runner import run_seed

    workers = args.workers or len(args.seeds)
    rows = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = {pool.submit(run_seed, cfg.to_dict(), s, args.out): s for s in args.seeds}
        for fut in as_completed(futures):
            seed = futures[fut]
            try:
                row = fut.result()
            except Exception as e:
                print(f"seed {seed} FAILED: {e!r} (see {args.out}/seed_{seed}/log.txt)", flush=True)
                continue
            rows.append(row)
            print(f"seed {seed}: arch {row['arch']} | final test AUC {row['final_test_auc']:.4f}", flush=True)
            if not args.no_register:
                register(cfg, row, args)

    if not rows:
        raise SystemExit("No seed finished")
    write_summary(cfg, sorted(rows, key=lambda r: r["seed"]), args.out)
    if len(rows) < len(args.seeds):
        raise SystemExit(f"{len(args.seeds) - len(rows)} seed(s) failed; rerun with --out {args.out}")


def register(cfg, row, args):
    """Add one finished seed to the run registry; a failure here never loses the results."""
    from engine.qas.registry import register_seed

    try:
        run = register_seed(cfg.to_dict(), row, args.out, runs_dir=args.runs_dir)
    except Exception as e:  # the pipeline outputs are already on disk
        print(f"seed {row['seed']}: registry write FAILED ({e!r}); results are in {args.out}", flush=True)
        return
    if run is None:
        print(f"seed {row['seed']}: already in the registry", flush=True)
    else:
        print(f"seed {row['seed']}: registered as {run.id}", flush=True)


def write_summary(cfg, rows, out):
    import numpy as np
    import pandas as pd

    df = pd.DataFrame(rows).drop(columns=["timings_s"])
    df.to_csv(os.path.join(out, "summary.csv"), index=False)
    aucs = df["final_test_auc"].values
    summary = {
        "gate_set": cfg.gate_set,
        "n_qubits": cfg.n_qubits,
        "n_layers": cfg.n_layers,
        "features": cfg.data.features,
        "normal_class": cfg.normal_class,
        "n_train": cfg.data.n_train,
        "seeds": [r["seed"] for r in rows],
        "final_test_auc_mean": float(np.mean(aucs)),
        "final_test_auc_std": float(np.std(aucs)),
        "tune_test_auc_mean": float(df["tune_test_auc"].mean()),
        "supernet_test_auc_mean": float(df["supernet_test_auc"].mean()),
        "per_seed": rows,
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    cols = ["seed", "arch", "cnots", "best_C", "best_gamma", "supernet_test_auc", "tune_test_auc", "final_test_auc"]
    print("\n" + df[cols].to_string(index=False))
    print(f"\nFinal test AUC: {np.mean(aucs):.4f} +/- {np.std(aucs):.4f} over {len(aucs)} seeds")
    print(f"Summary: {out}/summary.csv")


if __name__ == "__main__":
    main()
