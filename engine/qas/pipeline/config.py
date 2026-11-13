"""One config for every pipeline stage.

Defaults equal the defaults of the standalone scripts in scripts/qas/ (supernet_train_weights.py,
qas_search.py, validate_proxy.py, final_tunning.py, final_train.py), so a PipelineCfg()
reproduces what those scripts did when run without flags. The one deliberate difference is
SelectCfg.tie_break: the pipeline picks the winner by validation_loss, never test_auc.

"normal" is used in the QSVDD sense throughout: the only class trained on and the only
class in validation. DataCfg.normal_label names which MedMNIST class that is.
"""

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from typing import Any

# NORMAL_CLASS_NAMES: MedMNIST PneumoniaMNIST labels, "healthy" rather than MedMNIST's own
# "normal", which would clash with the QSVDD meaning of normal. Re-exported from here.
from engine.common.data import NORMAL_CLASS_NAMES
from engine.qas.search_space import GATE_SET


@dataclass
class DataCfg:
    dataset_id: int = 0  # 0 = PneumoniaMNIST, otherwise a UCI id
    normal_label: int = 1  # the class trained on; 1 = pneumonia, 0 = healthy
    n_train: int | None = 200  # None = the whole official split
    n_valid: int | None = 50
    # Precomputed features under experiment_data/, e.g. "pneumoniamnist_224/pneumonia_emeds_64"
    # (x_/y_train.txt, x_/y_test.txt). None = build images from MedMNIST / UCI (dataset_id).
    # The files have no validation split, so validation is carved from the train file's
    # normal-class rows; n_features must equal 2**n_qubits (amplitude embedding).
    features: str | None = None
    # Features only: validation = the normal-class rows of the stratified holdout of this many
    # rows (seed holdout_seed) that the QSVDD 6q uses, training = every other normal-class row
    # (3089 for pneumonia_emeds_64 with 524 / 42). Needs n_train = n_valid = None.
    # None = validation carved from the normal-class rows only (n_valid of them).
    valid_holdout: int | None = None
    holdout_seed: int = 42


@dataclass
class SupernetCfg:
    epochs: int = 400
    warmup_epochs: int | None = None  # None = 75% of epochs
    learning_rate: float = 0.001
    C: float = 0.1
    lambda_var: float = 0.1
    random_warmup: bool = True  # False = Levy flight + epsilon-greedy
    nas_limited: bool = False
    no_floor: bool = False


@dataclass
class SearchCfg:
    searcher: str = "tpe"  # "tpe" or "random"
    n_search: int = 500
    C: float = 0.1
    lambda_var: float = 0.1
    nas_limited: bool = False


@dataclass
class ValidateCfg:
    C: float = 0.1
    lambda_var: float = 0.1
    robust_iterations: int = 1000


@dataclass
class SelectCfg:
    objective_cols: list = field(
        default_factory=lambda: ["validation_loss", "cnots", "entanglement"]
    )
    directions: list = field(default_factory=lambda: ["min", "min", "min"])
    tie_break: str = "validation_loss"
    tie_break_direction: str = "min"


@dataclass
class TuneCfg:
    learning_rate: float = 0.001
    epochs: int = 400
    patience: int = 80
    batch_size: int = 20
    # None: an epoch is one shuffled pass over the training set (the original behaviour).
    # k: an epoch is k minibatch steps from a running permutation, so the step budget
    # (epochs * k) and the patience stay fixed whatever the training-set size.
    steps_per_eval: int | None = None
    C_values: list = field(default_factory=lambda: [0.1, 0.01, 0.001])
    gamma_values: list = field(default_factory=lambda: [0.1, 0.01, 0.001])


@dataclass
class TrainCfg:
    learning_rate: float = 0.001
    epochs: int = 400
    patience: int = 80
    batch_size: int = 20
    # None: an epoch is one shuffled pass over the training set (the original behaviour).
    # k: an epoch is k minibatch steps from a running permutation, so the step budget
    # (epochs * k) and the patience stay fixed whatever the training-set size.
    steps_per_eval: int | None = None
    noise: bool = False
    no_floor: bool = False


@dataclass
class PipelineCfg:
    seed: int = 0
    n_qubits: int = 8
    n_layers: int = 2
    n_experts: int = 5
    n_encode_layers: int = 1
    gate_set: str = GATE_SET
    data: DataCfg = field(default_factory=DataCfg)
    supernet: SupernetCfg = field(default_factory=SupernetCfg)
    search: SearchCfg = field(default_factory=SearchCfg)
    validate: ValidateCfg = field(default_factory=ValidateCfg)
    select: SelectCfg = field(default_factory=SelectCfg)
    tune: TuneCfg = field(default_factory=TuneCfg)
    train: TrainCfg = field(default_factory=TrainCfg)

    @property
    def normal_class(self) -> str:
        return NORMAL_CLASS_NAMES.get(self.data.normal_label, str(self.data.normal_label))

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({**self.to_dict(), "normal_class": self.normal_class}, f, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "PipelineCfg":
        return _build(cls, d)

    @classmethod
    def from_json(cls, path: str) -> "PipelineCfg":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def with_seed(self, seed: int) -> "PipelineCfg":
        return replace(self, seed=seed)


def _build(cls, d: dict):
    known = {f.name: f for f in fields(cls)}
    unknown = set(d) - set(known) - {"normal_class"}  # normal_class is derived, not stored
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")
    kwargs = {}
    for name, value in d.items():
        if name not in known:
            continue
        ftype = known[name].type
        kwargs[name] = _build(ftype, value) if is_dataclass(ftype) else value
    return cls(**kwargs)


def _parse_value(text: str) -> Any:
    """'20' -> 20, 'null' -> None, 'true' -> True, '[0.1, 0.01]' -> list; else the string."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def apply_overrides(cfg: PipelineCfg, overrides: list[str]) -> PipelineCfg:
    """Apply 'section.field=value' strings, e.g. 'supernet.epochs=20' or 'data.n_train=null'."""
    d = cfg.to_dict()
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"Override '{item}' is not of the form key=value")
        node = d
        *parents, leaf = key.split(".")
        for p in parents:
            if p not in node or not isinstance(node[p], dict):
                raise ValueError(f"Unknown config section '{p}' in '{item}'")
            node = node[p]
        if leaf not in node:
            raise ValueError(f"Unknown config field '{key}'")
        node[leaf] = _parse_value(raw)
    return PipelineCfg.from_dict(d)


def config_path(name: str) -> str:
    """A path as given, else a file of that name (with or without .json) in engine/qas/configs."""
    import os

    from engine.qas import CONFIGS_DIR

    if os.path.exists(name):
        return name
    for candidate in (CONFIGS_DIR / name, CONFIGS_DIR / f"{name}.json"):
        if candidate.exists():
            return str(candidate)
    raise SystemExit(f"Config '{name}' is neither a file nor a name in {CONFIGS_DIR}")


def _optional_int(text: str) -> int | None:
    return None if text.lower() in ("none", "full", "-1") else int(text)


def add_data_args(parser) -> None:
    """The DataCfg flags shared by every standalone stage script."""
    parser.add_argument(
        "--normal_label",
        type=int,
        default=DataCfg.normal_label,
        help="PneumoniaMNIST class trained on as normal: 1 = pneumonia (default), 0 = healthy",
    )
    parser.add_argument(
        "--n_train",
        type=_optional_int,
        default=DataCfg.n_train,
        help="Normal-class training images; 'full' = the whole split (default: 200)",
    )
    parser.add_argument(
        "--n_valid",
        type=_optional_int,
        default=DataCfg.n_valid,
        help="Normal-class validation images; 'full' = the whole split (default: 50)",
    )


def data_cfg_from_args(args) -> DataCfg:
    return DataCfg(
        dataset_id=args.dataset_id,
        normal_label=args.normal_label,
        n_train=args.n_train,
        n_valid=args.n_valid,
    )
