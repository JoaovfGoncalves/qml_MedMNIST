"""Final training of one architecture (standalone). Thin wrapper over pipeline.train.final_train."""

import argparse

from engine.qas.pipeline.config import DataCfg, PipelineCfg, TrainCfg, add_data_args
from engine.qas.pipeline.data import load_data
from engine.qas.pipeline.train import final_train


def parse_args():
    parser = argparse.ArgumentParser("QAS Final Train")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="learning rate")
    parser.add_argument("--epochs", type=int, default=400, help="num of training epochs")
    parser.add_argument("--patience", type=int, default=80, help="Early stopping patience")
    parser.add_argument("--C", type=float, default=0.1, help="C coefficient of the cost function")
    parser.add_argument(
        "--gamma", type=float, default=0.1, help="Gamma/Lambda coefficient of the cost function"
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--arch", type=str, default="", help="which architecture to use")
    parser.add_argument("--noise", action="store_true", default=False, help="use noise")
    parser.add_argument(
        "--save_dir", type=str, required=True, help="Directory to save the weights and logs"
    )
    parser.add_argument("--n_qubits", type=int, default=8, help="number of qubits")
    parser.add_argument("--n_encode_layers", type=int, default=1, help="number of encoder layers")
    parser.add_argument("--n_layers", type=int, default=2, help="number of layers")
    parser.add_argument(
        "--dataset_id",
        type=int,
        default=0,
        help="Dataset ID: 0 = PneumoniaMNIST, otherwise a UCI ID (default: 0)",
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
        n_encode_layers=args.n_encode_layers,
        data=DataCfg(args.dataset_id, args.normal_label, args.n_train, args.n_valid),
        train=TrainCfg(
            learning_rate=args.learning_rate,
            epochs=args.epochs,
            patience=args.patience,
            noise=args.noise,
            no_floor=args.no_floor,
        ),
    )
    final_train(cfg, load_data(cfg), args.arch, args.C, args.gamma, args.save_dir)


if __name__ == "__main__":
    main()
