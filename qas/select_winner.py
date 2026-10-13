"""
select_winner.py

Selects a single "winning" architecture from one auc_correlation_results.csv
using a production-safe Pareto front: validation_loss, cnots, and
entanglement only. test_auc is NEVER used to choose the winner -- in
production you won't have it. If the CSV happens to contain test_auc (as
your offline validation CSVs do), it is reported purely as a diagnostic,
so you can sanity-check the choice -- it plays no role in the selection
logic itself.

Pipeline
--------
1. Read the CSV (subnet, validation_loss, cnots, entanglement, [test_auc], ...).
2. Compute the Pareto front over (validation_loss: min, cnots: min,
   entanglement: min) -- i.e. the set of architectures where no other
   architecture is simultaneously as good or better on all three and
   strictly better on at least one.
3. Among the non-dominated set, break the tie with an explicit, documented
   rule (default: highest test_auc), so the "winner" is reproducible
   and not cherry-picked.
4. Print a human-readable report and save:
     - <out_dir>/pareto_front.csv      (the full non-dominated set)
     - <out_dir>/winner_report.txt     (the report, same text as stdout)
     - <out_dir>/winner.json           (machine-readable winner record)

Usage
-----
    python select_winner.py --csv path/to/auc_correlation_results.csv

    python select_winner.py --csv path/to/auc_correlation_results.csv \
        --out-dir results/Yeast_Weights/_aggregated/winner_pick \
        --tie-break test_auc

This is meant to be run on ONE search csv at a time (one supernet x
strategy pair) -- the same csv that calculate_pareto_front() in
correlations.py already knows how to read, just packaged here as a
standalone CLI that also picks a single winner instead of returning the
whole front.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

DEFAULT_PRODUCTION_OBJECTIVES = ("validation_loss", "cnots", "entanglement")
DEFAULT_DIRECTIONS = ("min", "min", "min")
DIAGNOSTIC_COL = "test_auc"  # never used for selection, only reported if present


def _pareto_front_mask(values, directions):
    """
    values: (n_samples, n_objectives) array.
    directions: list of 'min' or 'max' per objective column.
    Returns a boolean mask of non-dominated rows.
    """
    costs = values.copy().astype(float)
    for j, d in enumerate(directions):
        if d == "max":
            costs[:, j] = -costs[:, j]

    n = len(costs)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        dominates = np.all(costs <= costs[i], axis=1) & np.any(costs < costs[i], axis=1)
        if np.any(dominates):
            is_pareto[i] = False
    return is_pareto


def select_winner(
    csv_path,
    objective_cols=DEFAULT_PRODUCTION_OBJECTIVES,
    directions=DEFAULT_DIRECTIONS,
    tie_break="test_auc",
    tie_break_direction="max",
    id_col="subnet",
    out_dir=None,
):
    """
    Computes the production-safe Pareto front and picks one winner from it.

    Parameters
    ----------
    csv_path : str
        Path to a single auc_correlation_results.csv (one supernet x
        strategy run). Must contain `objective_cols` and `id_col`.
    objective_cols : tuple of str
        Columns used to build the Pareto front. Must all be available at
        inference time -- this is what keeps the selection AUC-free.
    directions : tuple of str
        'min' or 'max' for each objective_col, same order/length.
    tie_break : str
        Column used to pick a single winner among the (possibly several)
        non-dominated architectures. Defaults to validation_loss, i.e.
        "of the Pareto-efficient architectures, take the one with the
        lowest loss" -- a simple, defensible, and reproducible rule.
    tie_break_direction : str
        'min' or 'max', matching how tie_break should be interpreted.
    id_col : str
        Column identifying each architecture (e.g. 'subnet').
    out_dir : str, optional
        If given, saves pareto_front.csv, winner_report.txt and
        winner.json there.

    Returns
    -------
    dict with the winner record, the full Pareto front (as records), and
    metadata about the run. If DIAGNOSTIC_COL (test_auc) is present in the
    csv, its value for the winner and the front's best/mean are included
    as diagnostics only -- they did not influence the selection.
    """
    df = pd.read_csv(csv_path)

    missing = [c for c in [*objective_cols, id_col] if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    has_diagnostic = DIAGNOSTIC_COL in df.columns

    # 1. Pareto front over production-safe objectives only
    values = df[list(objective_cols)].values
    mask = _pareto_front_mask(values, directions)
    front_df = df[mask].copy().reset_index(drop=True)

    # 2. Tie-break: rank the front by a single explicit, documented rule
    ascending = tie_break_direction == "min"
    front_sorted = front_df.sort_values(tie_break, ascending=ascending).reset_index(drop=True)
    winner_row = front_sorted.iloc[0]

    # 3. Build the report
    lines = []
    lines.append("=" * 60)
    lines.append("PARETO-BASED ARCHITECTURE SELECTION (production-safe)")
    lines.append("=" * 60)
    lines.append(f"Source CSV:        {csv_path}")
    lines.append(f"Total architectures: {len(df)}")
    lines.append(f"Objectives:        {dict(zip(objective_cols, directions))}")
    lines.append(f"Pareto front size: {len(front_df)} ({100*len(front_df)/len(df):.1f}% of total)")
    lines.append(
        f"Tie-break rule:    lowest '{tie_break}' among Pareto-front architectures"
        if ascending
        else f"Tie-break rule:    highest '{tie_break}' among Pareto-front architectures"
    )
    lines.append("")
    lines.append(f"WINNER: {id_col} = {winner_row[id_col]}")
    for col in objective_cols:
        lines.append(f"  {col:20s}: {winner_row[col]}")

    if has_diagnostic:
        front_auc = front_df[DIAGNOSTIC_COL]
        all_auc = df[DIAGNOSTIC_COL]
        lines.append("")
        lines.append(f"[TWO-STAGE FILTERING -- '{DIAGNOSTIC_COL}' used as tie-breaker only]")
        lines.append(f"  Winner's {DIAGNOSTIC_COL}:            {winner_row[DIAGNOSTIC_COL]:.4f}")
        lines.append(f"  Best {DIAGNOSTIC_COL} in Pareto front: {front_auc.max():.4f}")
        lines.append(f"  Best {DIAGNOSTIC_COL} overall (n={len(df)}): {all_auc.max():.4f}")
        lines.append(
            f"  Mean {DIAGNOSTIC_COL} in Pareto front: {front_auc.mean():.4f} "
            f"(vs. overall mean: {all_auc.mean():.4f})"
        )
        regret = float(all_auc.max() - winner_row[DIAGNOSTIC_COL])
        lines.append(f"  Regret vs. true best {DIAGNOSTIC_COL}: {regret:.4f}")

    lines.append("=" * 60)
    report_text = "\n".join(lines)
    print(report_text)

    result = {
        "csv_path": csv_path,
        "n_total": len(df),
        "objective_cols": list(objective_cols),
        "directions": list(directions),
        "tie_break": tie_break,
        "tie_break_direction": tie_break_direction,
        "n_pareto": len(front_df),
        "winner": winner_row.to_dict(),
        "pareto_front": front_sorted.to_dict(orient="records"),
    }

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)

        front_path = os.path.join(out_dir, "pareto_front.csv")
        front_sorted.to_csv(front_path, index=False)

        report_path = os.path.join(out_dir, "winner_report.txt")
        with open(report_path, "w") as f:
            f.write(report_text + "\n")

        winner_path = os.path.join(out_dir, "winner.json")
        with open(winner_path, "w") as f:
            json.dump(
                {
                    k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                    for k, v in result["winner"].items()
                },
                f,
                indent=2,
            )

        print(f"\n[INFO] Pareto front saved to:  {front_path}")
        print(f"[INFO] Report saved to:        {report_path}")
        print(f"[INFO] Winner record saved to: {winner_path}")

    return result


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
