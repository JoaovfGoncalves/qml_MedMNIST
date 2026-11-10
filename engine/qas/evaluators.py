import math
from typing import Any, Sequence

from pennylane import numpy as np
from sklearn.metrics import roc_auc_score

from engine.qas.model import NAS_search_space, CircuitModel, CircuitSearchModel

# Autograd replaces a traced quantity with an ArrayBox during a gradient pass, so a
# loss is only a float once it has been through unwrap().
Traced = Any
Diagnostics = dict[str, float | bool]


def unwrap(x: Traced) -> Any:
    """Underlying value of an autograd ArrayBox, or x itself if it is already plain.

    Autograd wraps traced quantities during a gradient pass; reading ._value
    detaches them. Used both to keep R out of the gradient in pqsvdd_parts and
    to record diagnostics as plain numbers.
    """
    return getattr(x, "_value", x)


def pqsvdd_parts(
    phi: np.ndarray,
    C: float = 0.1,
    lambda_var: float = 0.1,
    q: float = 0.95,
    dispersion_floor: float | None = 0.01,
    eps: float = 1e-8,
) -> tuple[Traced, Diagnostics]:
    """Single definition of the PQSVDD loss (this project's own loss). R is detached.

    loss = R + C * mean(max(0, d - R)) + lambda_var * (R + eps) / max(Delta, floor), with d the
    squared distances to the batch mean, R their q-quantile and Delta their mean.

    phi is (n_samples, n_qubits). The returned loss stays traced so it can be
    differentiated; the diagnostics are plain numbers. dispersion_floor=None
    selects the unbounded Delta + eps form.

    Note (2026-11-10): with R detached, the repulsion term has zero gradient whenever
    Delta < dispersion_floor, because max() then returns the constant floor. On the PQSVDD
    runs Delta is ~1e-4 to 7e-3, below the 0.01 floor in >= 99.9 % of the final-training steps
    of 38 of the 40 canonical seeds (PipelineRun.floor_diagnostics), so the loss that trains is
    effectively R + C * hinge and lambda_var only shifts the loss value. Kept unchanged so the
    recorded runs stay reproducible.
    """
    c = np.mean(phi, axis=0)
    dist_sq = np.sum((phi - c) ** 2, axis=1)

    raw = unwrap(dist_sq)
    R = np.quantile(raw, q)  # detached: R must not contribute a gradient

    slack = np.maximum(0.0, dist_sq - R)
    dispersion = np.mean(dist_sq)
    den = np.maximum(dispersion, dispersion_floor) if dispersion_floor else dispersion + eps
    repulsion = (R + eps) / den
    loss = R + C * np.mean(slack) + lambda_var * repulsion

    mean_slack = np.mean(slack)
    disp_val = float(unwrap(dispersion))
    return loss, dict(
        R=float(R),
        dispersion=disp_val,
        slack=float(unwrap(mean_slack)),
        floor_active=bool(disp_val < (dispersion_floor or -1)),
    )


def cost_fn_qsvdd(
    params: np.ndarray,
    model: CircuitModel | CircuitSearchModel,
    inputs: np.ndarray,
    records: dict[str, list],
    subnet: Sequence[int] | None = None,
    C: float = 0.1,
    lambda_var: float = 0.1,
    q: float = 0.95,
    dispersion_floor: float | None = 0.01,
) -> Traced:
    """Optimiser-facing loss; appends its diagnostics to `records` as a side effect."""
    model.params = params
    phi = model(inputs) if subnet is None else model(inputs, subnet)
    loss, diag = pqsvdd_parts(phi, C, lambda_var, q, dispersion_floor=dispersion_floor)
    records["loss"].append(float(unwrap(loss)))
    records.setdefault("dispersion", []).append(diag["dispersion"])
    records.setdefault("floor_active", []).append(diag["floor_active"])
    return loss


def evaluate_proxy_loss(
    model: CircuitSearchModel,
    subnet: Sequence[int],
    data_valid: np.ndarray,
    expert_idx: int,
    C: float = 0.1,
    lambda_search: float = 0,
) -> float:
    """Ranking proxy. lambda_search defaults to 0, so the anti-collapse term does
    not enter the search criterion. Changing that changes the experiment."""
    model.params = model.params_space[expert_idx]
    phi = model(data_valid, subnet)
    loss, _ = pqsvdd_parts(phi, C=C, lambda_var=lambda_search, q=0.95)
    return float(unwrap(loss))


def test_fn_qsvdd(
    model: CircuitModel | CircuitSearchModel,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    X_train: np.ndarray,
    expert_idx: int | None = None,
    subnet: Sequence[int] | None = None,
    q: float = 0.95,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Test AUC, the per-sample scores behind it, and the labels as passed in.

    The centre comes from X_train, so the score is a distance to the training
    centroid shifted by R; the shift cannot change the AUC.
    """
    if expert_idx is not None:
        model.params = model.params_space[expert_idx]

    if subnet is None:
        phi_train, phi_test = model(X_train), model(X_test)
    else:
        phi_train, phi_test = model(X_train, subnet), model(X_test, subnet)

    c = np.mean(phi_train, axis=0)
    dist_sq_test = np.sum((phi_test - c) ** 2, axis=1)
    dist_sq_train = np.sum((phi_train - c) ** 2, axis=1)

    raw_dist = unwrap(dist_sq_train)
    R = np.quantile(raw_dist, q)

    y_pred = dist_sq_test - R
    return roc_auc_score(Y_test, y_pred), y_pred, Y_test


def expert_losses(
    model: CircuitSearchModel,
    subnet: Sequence[int],
    inputs: np.ndarray,
    n_experts: int,
    C: float = 0.1,
    lambda_var: float = 0.1,
    q: float = 0.95,
    _cache: dict | None = None,
) -> np.ndarray:
    """Loss of each expert on one subnet, shape (n_experts,)."""
    key = (tuple(subnet), C, lambda_var, q)
    if _cache is not None and key in _cache:
        return _cache[key]
    losses = []
    for i in range(n_experts):
        model.params = model.params_space[i]
        loss, _ = pqsvdd_parts(model(inputs, subnet), C, lambda_var, q)
        losses.append(float(unwrap(loss)))
    losses = np.array(losses)
    if _cache is not None:
        _cache[key] = losses
    return losses


def expert_qsvdd_evaluator(
    model: CircuitSearchModel,
    subnet: Sequence[int],
    inputs: np.ndarray,
    n_experts: int,
    temperature: float = 1.0,
    C: float = 0.1,
    lambda_var: float = 0.1,
    q: float = 0.95,
    cache: dict | None = None,
) -> int:
    """Sample an expert from a softmax over their losses; consumes RNG state."""
    losses = expert_losses(model, subnet, inputs, n_experts, C, lambda_var, q, _cache=cache)
    logits = -losses / temperature
    e = np.exp(logits - np.max(logits))
    return int(np.random.choice(range(n_experts), p=e / np.sum(e)))


def levy_flight_step(
    previous_subnet: Sequence[int],
    beta: float = 1.5,
    scale: float = 1.0,
    n_blocks: int | None = None,
) -> list[int]:
    """Mantegna Levy step in block-index space, clipped to [0, n_blocks - 1].

    n_blocks defaults to the 8-qubit space's size.
    """
    size = len(previous_subnet)

    # Mantegna algorithm
    sigma_u = (
        math.gamma(1 + beta)
        * np.sin(np.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
    ) ** (1 / beta)

    u = np.random.normal(0, sigma_u, size=size)
    v = np.random.normal(0, 1, size=size)

    step = u / (np.abs(v) ** (1 / beta))

    new_subnet = np.array(previous_subnet) + scale * step

    max_idx = (len(NAS_search_space) if n_blocks is None else n_blocks) - 1
    new_subnet = np.clip(np.round(new_subnet), 0, max_idx).astype(int)

    return new_subnet.tolist()
