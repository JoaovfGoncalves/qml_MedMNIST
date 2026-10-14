from engine.qas.pipeline.config import PipelineCfg
from engine.qas.select_winner import select_winner


def select(cfg: PipelineCfg, csv_path: str, out_dir: str) -> dict:
    """Pareto winner from auc_correlation_results.csv; writes winner.json to out_dir."""
    s = cfg.select
    result = select_winner(
        csv_path=csv_path,
        objective_cols=tuple(s.objective_cols),
        directions=tuple(s.directions),
        tie_break=s.tie_break,
        tie_break_direction=s.tie_break_direction,
        out_dir=out_dir,
    )
    return result["winner"]
