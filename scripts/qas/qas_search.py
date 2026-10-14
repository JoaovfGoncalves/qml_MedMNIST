"""Quantum Architecture Search (standalone). Thin wrapper over pipeline.search.search."""

import argparse
import json
import os
import time

from engine.qas.pipeline.config import DataCfg, PipelineCfg, SearchCfg, add_data_args
from engine.qas.pipeline.data import load_data
from engine.qas.pipeline.search import search
from engine.qas.pipeline.supernet import load_supernet_weights
from engine.qas.search_space import check_gate_set


def parse_args():
    parser = argparse.ArgumentParser("Quantum Architecture Search (QAS)")
    parser.add_argument(
        "--load_dir",
        type=str,
        required=True,
        help="Path to the trained supernet folder (e.g. results/qas/supernet-TRAIN-XXX)",
    )
    parser.add_argument(
        "--searcher",
        type=str,
        default="tpe",
        choices=["random", "tpe"],
        help="Search algorithm to use (default: tpe)",
    )
    parser.add_argument(
        "--n_search",
        type=int,
        default=500,
        help="Number of architectures to evaluate during search (default: 500)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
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
        "--dataset_id",
        type=int,
        default=0,
        help="Dataset ID: 0 = PneumoniaMNIST, otherwise a UCI ID (default: 0)",
    )
    parser.add_argument(
        "--nas_limited",
        action="store_true",
        default=False,
        help="Enable Density-Based Pruning for the NAS search space",
    )
    add_data_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    train_args_path = os.path.join(args.load_dir, "args.txt")
    if not os.path.exists(train_args_path):
        raise FileNotFoundError(f"File args.txt not found in {args.load_dir}.")
    with open(train_args_path, "r") as f:
        train_args = json.load(f)
    check_gate_set(train_args.get("gate_set"), train_args_path)

    cfg = PipelineCfg(
        seed=args.seed,
        n_qubits=train_args.get("n_qubits", 8),
        n_layers=train_args.get("n_layers", 2),
        n_experts=train_args.get("n_experts", 5),
        data=DataCfg(args.dataset_id, args.normal_label, args.n_train, args.n_valid),
        search=SearchCfg(
            searcher=args.searcher,
            n_search=args.n_search,
            C=args.C_value,
            lambda_var=args.lambda_cost_fn,
            nas_limited=args.nas_limited,
        ),
    )
    save_dir = os.path.join(args.load_dir, f'search_{args.searcher}_{time.strftime("%Y%m%d-%H%M%S")}')
    data = load_data(cfg)
    print(f"Loading trained weights from: {os.path.join(args.load_dir, 'supernet_weights.npy')}")
    search(cfg, data, load_supernet_weights(args.load_dir), save_dir)


if __name__ == "__main__":
    main()
