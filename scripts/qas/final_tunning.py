"""C/gamma fine tuning of one architecture (standalone). Thin wrapper over pipeline.tune.tune."""

import argparse

from engine.paths import QAS_RESULTS_DIR
from engine.qas.pipeline.config import DataCfg, PipelineCfg, TuneCfg, add_data_args
from engine.qas.pipeline.data import load_data
from engine.qas.pipeline.tune import tune


def parse_args():
    parser = argparse.ArgumentParser("QAS Fine Tuning")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="learning rate")
    parser.add_argument("--epochs", type=int, default=400, help="num of training epochs")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--arch", type=str, required=True, help="winning architecture (e.g., 59-141-14)"
    )
    parser.add_argument("--n_qubits", type=int, default=8, help="number of qubits")
    parser.add_argument("--n_encode_layers", type=int, default=1, help="number of encoder layers")
    parser.add_argument("--n_layers", type=int, default=2, help="number of layers")
    parser.add_argument(
        "--dataset_id", type=int, default=0, help="Dataset ID: 0 = PneumoniaMNIST, otherwise a UCI ID"
    )
    parser.add_argument("--patience", type=int, default=80, help="Early stopping patience")
    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="Output folder (default: results/qas/fine_tunning_<arch>_ds<dataset_id>)",
    )
    add_data_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = PipelineCfg(
        seed=args.seed,
        n_qubits=args.n_qubits,
        n_layers=args.n_layers,
        n_encode_layers=args.n_encode_layers,
        data=DataCfg(args.dataset_id, args.normal_label, args.n_train, args.n_valid),
        tune=TuneCfg(learning_rate=args.learning_rate, epochs=args.epochs, patience=args.patience),
    )
    save_dir = args.save_dir or str(QAS_RESULTS_DIR / f"fine_tunning_{args.arch}_ds{args.dataset_id}")
    tune(cfg, load_data(cfg), args.arch, save_dir)


if __name__ == "__main__":
    main()
