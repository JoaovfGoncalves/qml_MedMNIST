"""Supernet training (standalone). Thin wrapper over pipeline.supernet.train_supernet."""

import argparse
import time

from engine.paths import QAS_RESULTS_DIR
from engine.qas.pipeline.config import PipelineCfg, SupernetCfg, add_data_args, data_cfg_from_args
from engine.qas.pipeline.data import load_data
from engine.qas.pipeline.supernet import train_supernet


def parse_args():
    parser = argparse.ArgumentParser("Supernet Training")
    parser.add_argument(
        "--dataset_id",
        type=int,
        default=0,
        help="Dataset ID: 0 = PneumoniaMNIST, otherwise a UCI ID (default: 0)",
    )
    parser.add_argument(
        "--epochs", type=int, default=400, help="Number of training epochs (default: 400)"
    )
    parser.add_argument(
        "--warmup_epochs",
        type=int,
        default=None,
        help="Number of warmup epochs (default: 75%% of epochs)",
    )
    parser.add_argument(
        "--save",
        type=str,
        default="TRAIN",
        help="Experiment name used in the output folder (default: TRAIN)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--n_qubits", type=int, default=8, help="Number of qubits (default: 8)")
    parser.add_argument("--n_layers", type=int, default=2, help="Number of ansatz layers (default: 2)")
    parser.add_argument(
        "--n_experts", type=int, default=5, help="Number of experts / weight sets (default: 5)"
    )
    parser.add_argument(
        "--epsilon_greedy",
        dest="random_warmup",
        action="store_false",
        default=True,
        help="Disable random warmup and use Epsilon-Greedy with Lévy Flight instead",
    )
    parser.add_argument(
        "--lambda_cost_fn",
        type=float,
        default=0.1,
        help="Lambda coefficient for the cost function (default: 0.1)",
    )
    parser.add_argument(
        "--C_value", type=float, default=0.1, help="C-value for the cost function (default: 0.1)"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=0.001, help="Adam learning rate (default: 0.001)"
    )
    parser.add_argument(
        "--nas_limited",
        action="store_true",
        default=False,
        help="Enable Density-Based Pruning for the NAS search space",
    )
    parser.add_argument(
        "--no_floor",
        action="store_true",
        default=False,
        help="Disable the dispersion floor (use Eq. 6 as written: Delta + eps)",
    )
    add_data_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = PipelineCfg(
        seed=args.seed,
        n_qubits=args.n_qubits,
        n_layers=args.n_layers,
        n_experts=args.n_experts,
        data=data_cfg_from_args(args),
        supernet=SupernetCfg(
            epochs=args.epochs,
            warmup_epochs=args.warmup_epochs,
            learning_rate=args.learning_rate,
            C=args.C_value,
            lambda_var=args.lambda_cost_fn,
            random_warmup=args.random_warmup,
            nas_limited=args.nas_limited,
            no_floor=args.no_floor,
        ),
    )
    out_dir = str(QAS_RESULTS_DIR / f'supernet-{args.save}-{time.strftime("%Y%m%d-%H%M%S")}')
    print(f"[{out_dir}] Loading dataset ID: {args.dataset_id}...")
    train_supernet(cfg, load_data(cfg), out_dir)


if __name__ == "__main__":
    main()
