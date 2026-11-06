"""Start scripts/run_pipeline.py in the background from a notebook and follow it.

The pipeline runs in its own process session, so it keeps going if the notebook kernel is
restarted or closed; its console output goes to <pipeline>/driver.log, and each seed logs to
<pipeline>/seed_S/log.txt as usual. PipelineRun(out).status() reports progress.
"""

import subprocess
import sys
import time
from pathlib import Path

from engine.paths import QAS_RESULTS_DIR, REPO_ROOT

DRIVER = REPO_ROOT / "scripts" / "run_pipeline.py"


def default_out(cfg) -> Path:
    """The folder name run_pipeline.py picks for this PipelineCfg.

    8-qubit, 2-layer runs keep the original pipeline_<gates>_<class>_n<N>-<stamp> name; other
    shapes add <q>q<l>l after the gate set, e.g. pipeline_rxry_6q3l_pneumonia_n200-<stamp>, and a
    non-default searcher is named too (pipeline_rxry_6q3l_random_pneumonia_n200-<stamp>).
    The name is not reserved: use claim_out() to create it, so that two launches in the same
    second never share a folder.
    """
    n = "full" if cfg.data.n_train is None else cfg.data.n_train
    stamp = time.strftime("%Y%m%d-%H%M%S")
    shape = "" if (cfg.n_qubits, cfg.n_layers) == (8, 2) else f"_{cfg.n_qubits}q{cfg.n_layers}l"
    searcher = "" if cfg.search.searcher == "tpe" else f"_{cfg.search.searcher}"
    return QAS_RESULTS_DIR / f"pipeline_{cfg.gate_set}{shape}{searcher}_{cfg.normal_class}_n{n}-{stamp}"


def claim_out(cfg) -> Path:
    """Create and return a NEW pipeline folder for cfg: default_out(cfg), or the same name with
    -2, -3, ... when it already exists. mkdir(exist_ok=False) makes the claim atomic, so
    concurrent launches (e.g. E1 and E2 started together) get distinct folders.

    (On 2026-11-04 two launches in the same second shared
    pipeline_rxry_6q3l_pneumonia_n200-20261104-154412, the second requested_config.json
    overwrote the first, and both ran the random searcher.)
    """
    base = default_out(cfg)
    for k in range(1, 1000):
        out = base if k == 1 else base.with_name(f"{base.name}-{k}")
        try:
            out.mkdir(parents=True, exist_ok=False)
            return out
        except FileExistsError:
            continue
    raise RuntimeError(f"could not claim a new folder next to {base}")


def start_pipeline(config=None, overrides=(), seeds=(0, 1, 2, 3, 4), out=None, workers=None,
                   register=True, python=None):
    """Launch the driver; returns (process, out_dir, driver_log).

    config is a PipelineCfg, a JSON path, or a name in engine/qas/configs; overrides are
    'section.field=value' strings applied on top. Pass out=<existing folder> to resume.
    """
    from engine.qas.pipeline.config import PipelineCfg

    cmd = [python or sys.executable, str(DRIVER), "--seeds", *map(str, seeds)]
    if isinstance(config, PipelineCfg):
        cfg = config
        if out is None:
            out = claim_out(cfg)
        Path(out).mkdir(parents=True, exist_ok=True)
        cfg_path = Path(out) / "requested_config.json"
        if cfg_path.exists():
            # resuming: the folder must have been started with this very config
            if PipelineCfg.from_json(str(cfg_path)).to_dict() != cfg.to_dict():
                raise ValueError(f"{cfg_path} differs from the requested config; pass out=None "
                                 "for a new folder, or resume with the config it was started with")
        else:
            cfg.to_json(str(cfg_path))
        cmd += ["--config", str(cfg_path)]
    elif config is not None:
        cmd += ["--config", str(config)]
    for item in overrides:
        cmd += ["--set", item]
    if out is None:
        # resolve the config the same way the driver will, to know the folder up front
        from engine.qas.pipeline.config import apply_overrides, config_path

        base = PipelineCfg.from_json(config_path(str(config))) if config else PipelineCfg()
        out = claim_out(apply_overrides(base, list(overrides)))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cmd += ["--out", str(out)]
    if workers:
        cmd += ["--workers", str(workers)]
    if not register:
        cmd.append("--no-register")

    log = out / "driver.log"
    with open(log, "ab") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT),
                                start_new_session=True)
    print(f"QAS pipeline started (pid {proc.pid})\n  folder: {out}\n  log:    {log}")
    return proc, out, log


def tail(path, n=20) -> str:
    path = Path(path)
    if not path.exists():
        return ""
    return "\n".join(path.read_text(errors="replace").splitlines()[-n:])


def status(out):
    """Progress of a (possibly just started) pipeline folder: PipelineRun.status() once the
    driver has written its config, else an empty table."""
    import pandas as pd

    from engine.qas.load import PipelineRun

    try:
        return PipelineRun(out).status()
    except FileNotFoundError:
        return pd.DataFrame(columns=["seed", "stages_done", "minutes", "finished", "last_log_line"])
