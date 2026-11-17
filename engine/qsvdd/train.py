"""QSVDD loss, training and evaluation on top of the QCNN QNode."""

import time
import warnings

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.metrics import roc_auc_score, roc_curve

from engine.qsvdd.circuit import get_observables, qcnn_qnode
from engine.qsvdd.config import BATCH_SIZE, LEARNING_RATE, NUM_PARAMS_PER_CONV, SEED, STEPS
from engine.qsvdd.data import subsample

warnings.filterwarnings("ignore", message="Casting complex values to real",
                        module=r"autograd\.numpy\.numpy_vjps")


def batch_predict(qnode, X, params, latent_dim, chunk=256):
    """Evaluate the QCNN on a whole array of images at once.

    PennyLane broadcasts AmplitudeEmbedding over a leading batch axis, so the
    entire batch is one circuit execution instead of one call per image. This is
    numerically identical to the old per-image loop (checked to ~1e-16 on both
    values and gradients, every latent_dim) and ~30x faster. Large test sets are
    processed in chunks to bound peak memory."""
    outs = []
    for start in range(0, len(X), chunk):
        block = pnp.array(X[start:start + chunk])
        out = qnode(block, params, latent_dim)
        if latent_dim == 1:
            outs.append(pnp.reshape(out, (-1, 1)))
        else:
            outs.append(pnp.stack(out, axis=-1))
    return outs[0] if len(outs) == 1 else pnp.concatenate(outs, axis=0)


def svdd_loss(params, X_batch, latent_dim, qnode):
    """Eq. 5 of the paper with c = 0 (unused by train_qsvdd, which takes a center)."""
    preds = batch_predict(qnode, X_batch, params, latent_dim)
    return pnp.mean(pnp.sum(preds ** 2, axis=1))


def compute_data_driven_center(X_subset, latent_dim, params, qnode=qcnn_qnode):
    preds = batch_predict(qnode, X_subset, params, latent_dim)
    return pnp.mean(preds, axis=0)


def svdd_loss_with_center(params, X_batch, latent_dim, qnode, center):
    preds = batch_predict(qnode, X_batch, params, latent_dim)
    return pnp.mean(pnp.sum((preds - center) ** 2, axis=1))


def svdd_loss_batch_center(params, X_batch, latent_dim, qnode):
    """SVDD loss against the minibatch's own mean latent: the batch total variance.

    The batch mean is left attached to the graph; detaching it gives the same gradient,
    since the residuals z_i - mean_j z_j sum to zero."""
    preds = batch_predict(qnode, X_batch, params, latent_dim)
    return pnp.mean(pnp.sum((preds - pnp.mean(preds, axis=0)) ** 2, axis=1))


def train_qsvdd(X_train, latent_dim, qnode=qcnn_qnode, steps=STEPS, lr=LEARNING_RATE,
                batch_size=BATCH_SIZE, seed=SEED, verbose_every=20,
                use_data_driven_center=True, center_subsample_size=100,
                X_val=None, y_val=None, eval_every=25, record=None, batch_center=False):
    """Train the QCNN with the SVDD objective (Eq. 5, unchanged from the paper).

    If X_val/y_val are supplied, validation AUC is measured every `eval_every`
    steps and the parameters of the BEST-scoring checkpoint are returned instead
    of the final ones. This matters here because the loss and the AUC are
    anticorrelated on this data: the loss keeps falling while validation AUC peaks
    early and then degrades, so running to `steps` returns a worse model than one
    that was available part-way through. Selection uses the validation split only;
    the test split is never consulted during training.

    With X_val=None the final params are returned and val_hist is empty.

    batch_center=True replaces the fixed centre by the mean latent of each minibatch under
    the current params (svdd_loss_batch_center); use_data_driven_center and
    center_subsample_size are then ignored. Every scoring (validation checkpoints, the
    returned centre) uses c*(p) = mean latent of the whole X_train under the params p being
    scored, so the returned `center` is c* of the returned params. The rng is consumed as in
    the default mode, so a seed gives the same init params and minibatches in both modes.

    If a dict is passed as `record`, it is filled with best_step, best_val_auc,
    final_val_auc, elapsed_s, init_loss / final_loss and two arrays, _params_init and
    _params_final (the step-0 and step-`steps` parameters, before early-stopping
    selection). With batch_center it also gets _center_init / _center_final, c* of those two
    parameter sets. Keys starting with "_" are not scalar metrics; run_and_log pops them.

    Returns (params, loss_history, center, val_hist)."""
    rng = np.random.RandomState(seed)
    n_params = NUM_PARAMS_PER_CONV * 5
    params = pnp.array(rng.standard_normal(n_params), requires_grad=True)
    params_init = pnp.array(params, requires_grad=False)

    center_init = center_final = None
    if batch_center:
        def center_of(p):
            return pnp.array(compute_data_driven_center(X_train, latent_dim, p, qnode),
                             requires_grad=False)
        center = None    # c* of the returned params, set after training
    elif use_data_driven_center:
        center_subset = subsample(X_train, center_subsample_size, seed=seed)
        center = compute_data_driven_center(center_subset, latent_dim, params, qnode)
        center = pnp.array(center, requires_grad=False)
    else:
        latent_size = len(get_observables(latent_dim))
        center = pnp.zeros(latent_size, requires_grad=False)

    opt = qml.AdamOptimizer(stepsize=lr)
    loss_history, val_hist = [], []
    best_auc, best_params, best_step, best_center = -1.0, None, None, center

    def _val_auc(p, c):
        z = batch_predict(qnode, X_val, p, latent_dim)
        s = np.array(pnp.sum((z - c) ** 2, axis=1), dtype=float)
        return float(roc_auc_score(y_val, s))

    t0 = time.time()
    for it in range(steps):
        if X_val is not None and it % eval_every == 0:
            c = center_of(params) if batch_center else center
            if batch_center and it == 0:
                center_init = c
            a = _val_auc(params, c)
            val_hist.append((it, a))
            if a > best_auc:
                best_auc, best_params, best_step = a, pnp.array(params, requires_grad=False), it
                best_center = c
        idx = rng.randint(0, len(X_train), size=batch_size)
        X_batch = X_train[idx]
        if batch_center:
            loss_fn = lambda v: svdd_loss_batch_center(v, X_batch, latent_dim, qnode)
        else:
            loss_fn = lambda v: svdd_loss_with_center(v, X_batch, latent_dim, qnode, center)
        params, loss_val = opt.step_and_cost(loss_fn, params)
        loss_history.append(float(loss_val))
        if verbose_every and it % verbose_every == 0:
            print(f"  step {it:4d} | loss {loss_val:.5f} | {time.time() - t0:6.1f}s elapsed")

    params_final = pnp.array(params, requires_grad=False)
    if batch_center:
        center_final = center_of(params_final)
        if center_init is None:
            center_init = center_of(params_init)
    if X_val is not None:
        c = center_final if batch_center else center
        a = _val_auc(params, c)
        val_hist.append((steps, a))
        if a > best_auc:
            best_auc, best_params, best_step = a, pnp.array(params, requires_grad=False), steps
            best_center = c
        if verbose_every:
            print(f"  early stopping: best val AUC {best_auc:.4f} at step {best_step} "
                  f"(step {steps} val AUC {a:.4f}, gave up {a - best_auc:+.4f})")
        params = best_params
    if batch_center:
        center = best_center if X_val is not None else center_final

    if record is not None:
        record.update(elapsed_s=round(time.time() - t0, 2),
                      init_loss=loss_history[0] if loss_history else None,
                      final_loss=loss_history[-1] if loss_history else None,
                      _params_init=params_init, _params_final=params_final)
        if batch_center:
            record.update(_center_init=center_init, _center_final=center_final)
        if X_val is not None:
            record.update(best_step=best_step, best_val_auc=float(best_auc),
                          final_val_auc=float(a))

    return params, loss_history, center, val_hist


def evaluate_qsvdd(params, X_test, y_test_anomaly, latent_dim, center, qnode=qcnn_qnode):
    """(auc, fpr, tpr, scores); the score is the squared distance to the center."""
    preds = batch_predict(qnode, X_test, params, latent_dim)
    scores = np.array(pnp.sum((preds - center) ** 2, axis=1), dtype=float)
    auc = roc_auc_score(y_test_anomaly, scores)
    fpr, tpr, _ = roc_curve(y_test_anomaly, scores)
    return auc, fpr, tpr, scores
