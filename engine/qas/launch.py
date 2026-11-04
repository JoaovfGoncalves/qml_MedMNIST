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
    shapes add <q>q<l>l after the gate set, e.g. pipeline_rxry_6q3l_pneumonia_n200-<stamp>.
    """
    n = "full" if cfg.data.n_train is None else cfg.data.n_train
    stamp = time.strftime("%Y%m%d-%H%M%S")
    shape = "" if (cfg.n_qubits, cfg.n_layers) == (8, 2) else f"_{cfg.n_qubits}q{cfg.n_layers}l"
    return QAS_RESULTS_DIR / f"pipeline_{cfg.gate_set}{shape}_{cfg.normal_class}_n{n}-{stamp}"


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
            out = default_out(cfg)
        Path(out).mkdir(parents=True, exist_ok=True)
        cfg_path = Path(out) / "requested_config.json"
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
        out = default_out(apply_overrides(base, list(overrides)))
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
