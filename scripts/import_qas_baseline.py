#!/usr/bin/env python3
"""Register the 5-seed QAS baseline of 2026-09-30 in results/runs/index.csv.

That pipeline ran on the pre-package code (commit 6704684) and its folder uses the old
layout, so it is recorded with status="imported" and a provenance column rather than as a
"finished" run of the current code. The numbers come straight from its summary.csv; the
config is the PipelineCfg defaults of that code (pneumonia as the normal class, n_train=200,
n_valid=50), confirmed by its logs ("Train: 200 | Validation: 50").

Idempotent: re-running replaces these rows rather than duplicating them.

    python scripts/import_qas_baseline.py [--dry-run]
"""

import argparse

import pandas as pd

from engine.common import tracking as xlog
from engine.paths import QAS_RESULTS_DIR
from engine.qas.pipeline.config import PipelineCfg
from engine.qas.registry import QUESTION, RUN_NAME, _rel, common_config, flat_config

PIPELINE = QAS_RESULTS_DIR / "pipeline_rxry-20260930-152618"
SOURCE_COMMIT = "6704684"
PROVENANCE = (f"{_rel(PIPELINE)} (legacy layout), produced by commit {SOURCE_COMMIT} "
              "before the engine package refactor")


def build_rows():
    cfg = PipelineCfg(gate_set="rxry").to_dict()
    summary = pd.read_csv(PIPELINE / "summary.csv")
    rows = []
    for rec in summary.to_dict("records"):
        seed = int(rec["seed"])
        config = {**common_config(cfg, rec), **flat_config(cfg), "seed": seed,
                  "pipeline_dir": _rel(PIPELINE)}
        metrics = {k: v for k, v in rec.items()
                   if k not in ("seed", "arch", "supernet_dir", "search_dir")}
        row = {
            "run_id": f"imported_{PIPELINE.name}_s{seed}",
            "timestamp": "2026-09-30T15:26:18-03:00",
            "name": RUN_NAME,
            "question": QUESTION,
            "status": "imported",
            "duration_s": None,
            "git_sha": SOURCE_COMMIT,
            "git_dirty": None,
            "tags": "qas|rxry|pneumonia|imported",
            "notes": "5-seed QAS baseline, legacy layout; see results/qas/",
            "parent_run": None,
            "provenance": PROVENANCE,
        }
        row.update({f"cfg.{k}": v for k, v in config.items()})
        row.update({f"m.{k}": v for k, v in metrics.items()})
        row["m.test_auc"] = rec["final_test_auc"]
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the rows and exit")
    args = ap.parse_args()

    rows = build_rows()
    if args.dry_run:
        for r in rows:
            print(f"{r['run_id']:<55} arch {r['cfg.arch']:<8} test AUC {r['m.test_auc']:.4f}")
        return

    if xlog.INDEX_PATH.exists():
        existing = pd.read_csv(xlog.INDEX_PATH)
        ids = {r["run_id"] for r in rows}
        kept = existing[~existing["run_id"].isin(ids)]
        if len(kept) != len(existing):
            print(f"replacing {len(existing) - len(kept)} previously imported row(s)")
            kept.to_csv(xlog.INDEX_PATH, index=False)
    for r in rows:
        xlog.append_index_row(r)
    print(f"wrote {len(rows)} imported QAS rows to {xlog.INDEX_PATH}")


if __name__ == "__main__":
    main()
