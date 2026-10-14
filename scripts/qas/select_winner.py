"""Pareto winner from one auc_correlation_results.csv (standalone CLI).

Thin wrapper over engine.qas.select_winner.select_winner; see that module for the method.
Note the CLI default tie-break is test_auc (kept from the original script), whereas the
pipeline's SelectCfg breaks ties on validation_loss.
"""

import argparse

from engine.qas.select_winner import DEFAULT_DIRECTIONS, DEFAULT_PRODUCTION_OBJECTIVES, select_winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="Path to a single auc_correlation_results.csv")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Directory to save pareto_front.csv / winner_report.txt / winner.json",
    )
    parser.add_argument(
        "--objective-cols",
        nargs="+",
        default=list(DEFAULT_PRODUCTION_OBJECTIVES),
        help=f"Columns to build the Pareto front from (default: {DEFAULT_PRODUCTION_OBJECTIVES})",
    )
    parser.add_argument(
        "--directions",
        nargs="+",
        default=list(DEFAULT_DIRECTIONS),
        help="'min' or 'max' per objective column, same order (default: all 'min')",
    )
    parser.add_argument(
        "--tie-break",
        default="test_auc",
        help="Column used to pick a single winner among Pareto-front architectures",
    )
    parser.add_argument("--tie-break-direction", default="max", choices=["min", "max"])
    parser.add_argument("--id-col", default="subnet")
    args = parser.parse_args()

    if len(args.objective_cols) != len(args.directions):
        parser.error("--objective-cols and --directions must have the same length")

    select_winner(
        csv_path=args.csv,
        objective_cols=tuple(args.objective_cols),
        directions=tuple(args.directions),
        tie_break=args.tie_break,
        tie_break_direction=args.tie_break_direction,
        id_col=args.id_col,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
