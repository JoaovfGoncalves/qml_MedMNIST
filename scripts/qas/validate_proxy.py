"""Unsupervised proxy validation (standalone). Thin wrapper over pipeline.validate.validate."""

import argparse
import json
import os

from engine.qas.pipeline.config import DataCfg, PipelineCfg, ValidateCfg, add_data_args
from engine.qas.pipeline.data import load_data
from engine.qas.pipeline.search import load_ranking
from engine.qas.pipeline.supernet import load_supernet_weights
from engine.qas.pipeline.validate import validate
from engine.qas.search_space import check_gate_set


def parse_args():
    parser = argparse.ArgumentParser("Unsupervised Proxy Validation")
    parser.add_argument(
        "--load_dir",
        type=str,
        required=True,
        help="Path to the search results folder (e.g. results/qas/supernet-XXX/search_tpe_YYY)",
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
        "--robust_iterations",
        type=int,
        default=1000,
        help="Number of bootstrap resamples for the robust Mann-Whitney test (default: 1000)",
    )
    add_data_args(parser)
    args = parser.parse_args()
    # load_dir is consumed both by os.path.join and by os.path.dirname below; a
    # trailing slash would make dirname return the search folder itself, so the
    # supernet weights would be looked up one level too deep.
    args.load_dir = os.path.normpath(args.load_dir)
    return args


def main():
    args = parse_args()
    results_file = os.path.join(args.load_dir, "nas_result_sorted.txt")
    if not os.path.exists(results_file):
        raise FileNotFoundError(f"Results file not found: {results_file}")

    # The circuit shape lives in the supernet's args.txt, one level up
    supernet_dir = os.path.dirname(args.load_dir)
    with open(os.path.join(supernet_dir, "args.txt"), "r") as f:
        supernet_config = json.load(f)
    check_gate_set(supernet_config.get("gate_set"), os.path.join(supernet_dir, "args.txt"))

    cfg = PipelineCfg(
        seed=args.seed,
        n_qubits=supernet_config.get("n_qubits", 8),
        n_layers=supernet_config.get("n_layers", 2),
        n_experts=supernet_config.get("n_experts", 5),
        data=DataCfg(args.dataset_id, args.normal_label, args.n_train, args.n_valid),
        validate=ValidateCfg(
            C=args.C_value, lambda_var=args.lambda_cost_fn, robust_iterations=args.robust_iterations
        ),
    )
    print(f"Reading configuration from: {args.load_dir}")
    data = load_data(cfg)
    print(f"Loading supernet weights from: {os.path.join(supernet_dir, 'supernet_weights.npy')}")
    validate(cfg, data, load_supernet_weights(supernet_dir), load_ranking(args.load_dir), args.load_dir)


if __name__ == "__main__":
    main()
