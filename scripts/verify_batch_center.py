"""Audit of the per-batch centre QSVDD (train_qsvdd(batch_center=True)); read-only for the repo.

Checks G-L of the audit numerically on a few images and steps (float64, fixed seeds), and
summarises M from the run folders already in results/runs. It never writes to
results/runs: the one end-to-end run_and_log check logs into a TemporaryDirectory, and M
finds run folders by glob instead of reading results/runs/index.csv.

    python scripts/verify_batch_center.py --qubits 8
    python scripts/verify_batch_center.py --qubits 6
"""

import argparse
import glob
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np                       # noqa: E402
import pennylane as qml                  # noqa: E402
from pennylane import numpy as pnp       # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import engine.qsvdd.train as T           # noqa: E402
from engine.paths import RUNS_DIR        # noqa: E402
from engine.qsvdd import config as C     # noqa: E402
from engine.qsvdd.circuit import get_qnode  # noqa: E402
from engine.qsvdd.data import OCCData    # noqa: E402

LATENT_DIMS = (1, 3, 6, 9, 12, 15)
B = 8            # batch size of the checks: differs from every d', so a wrong axis cannot hide
N_SMALL = 64     # training subset for K / L / E
SEED = 0
RESULTS = []     # (item, name, passed, value, tol)


def check(item, name, value, tol, passed=None):
    ok = bool(value <= tol) if passed is None else bool(passed)
    RESULTS.append(dict(item=item, check=name, passed=ok, value=float(value), tol=tol))
    print(f"  [{'PASS' if ok else 'FAIL'}] {item} {name}: {value:.3e} (tol {tol:.0e})")
    return ok


def val(x):
    """Strip autograd boxes."""
    while hasattr(x, "_value"):
        x = x._value
    return np.asarray(x, dtype=np.float64)


def phi_per_sample(qnode, X, params, ld, diff=False):
    """P1 one image at a time (no broadcasting): the independent reference, shape (n, d')."""
    rows = []
    for x in X:
        out = qnode(pnp.array(x, requires_grad=False), params, ld)
        rows.append(pnp.reshape(pnp.stack(out), (-1,)) if isinstance(out, (list, tuple))
                    else pnp.reshape(out, (1,)))
    Z = pnp.stack(rows)
    return Z if diff else val(Z)


class PnpProxy:
    """Stands in for `pnp` inside engine.qsvdd.train: records every mean(..., axis=0)."""

    def __init__(self):
        self.calls, self.tag = [], None

    def __getattr__(self, name):
        return getattr(pnp, name)

    def mean(self, a, axis=None, **kw):
        r = pnp.mean(a, axis=axis, **kw)
        if axis == 0:
            self.calls.append(dict(tag=self.tag, value=val(r), input=val(a)))
        return r


def file_sig(path):
    p = Path(path)
    if not p.exists():
        return None
    return dict(size=p.stat().st_size, mtime=p.stat().st_mtime,
                md5=hashlib.md5(p.read_bytes()).hexdigest())


# ----------------------------------------------------------------------------------------
def load_data(qubits):
    if qubits == 8:
        from engine.qsvdd.data import load_occ_data
        return load_occ_data(C.NORMAL_LABEL)
    from engine.qsvdd.data import load_feature_occ
    return load_feature_occ(C.FEATURES_6Q)


def checks_G_to_J(qnode, Xtr, rng):
    print("\n== G, C, H, I, J: one fixed batch and fixed params, every d' ==")
    idx = rng.randint(0, len(Xtr), size=B)
    Xb = Xtr[idx]
    other = Xtr[rng.randint(0, len(Xtr), size=B)]
    p = pnp.array(rng.standard_normal(C.N_PARAMS), requires_grad=True)
    rows = []
    for ld in LATENT_DIMS:
        print(f" d' = {ld}")
        Z = phi_per_sample(qnode, Xb, val(p), ld)
        mean_ref = Z.mean(axis=0)

        # G, C: the c_t the code computes inside svdd_loss_batch_center (train.py:60)
        proxy = PnpProxy()
        orig_pnp, T.pnp = T.pnp, proxy
        try:
            proxy.tag = "loss"
            loss_code = float(val(T.svdd_loss_batch_center(pnp.array(val(p)), Xb, ld, qnode)))
        finally:
            T.pnp = orig_pnp
        cts = [c for c in proxy.calls if c["tag"] == "loss"]
        assert len(cts) == 1, f"expected one mean(axis=0) in the loss, got {len(cts)}"
        c_t, preds = cts[0]["value"], cts[0]["input"]
        check("C", f"d'={ld} c_t shape {c_t.shape} == ({ld},), preds {preds.shape}",
              0.0, 0.0, passed=(c_t.shape == (ld,) and preds.shape == (B, ld)))
        check("G", f"d'={ld} max|c_t - mean_axis0(P1 per sample)|",
              np.max(np.abs(c_t - mean_ref)), 1e-10)
        check("G", f"d'={ld} max|preds(broadcast) - P1 per sample|",
              np.max(np.abs(preds - Z)), 1e-10)

        # H: grad of the loss wrt c at c_t (autograd and central finite differences)
        p_const = pnp.array(val(p), requires_grad=False)
        f_c = lambda c: T.svdd_loss_with_center(p_const, Xb, ld, qnode, c)  # noqa: E731
        g_auto = val(qml.grad(f_c)(pnp.array(c_t, requires_grad=True)))
        eps, g_fd = 1e-5, np.zeros(ld)
        for k in range(ld):
            e = np.zeros(ld)
            e[k] = eps
            g_fd[k] = (float(val(f_c(pnp.array(c_t + e, requires_grad=False))))
                       - float(val(f_c(pnp.array(c_t - e, requires_grad=False))))) / (2 * eps)
        check("H", f"d'={ld} ||dL/dc|| at c_t (autograd)", np.linalg.norm(g_auto), 1e-8)
        check("H", f"d'={ld} ||dL/dc|| at c_t (finite differences)", np.linalg.norm(g_fd), 1e-8)
        g_zero = val(qml.grad(f_c)(pnp.zeros(ld, requires_grad=True)))
        print(f"    (control: ||dL/dc|| at c = 0 is {np.linalg.norm(g_zero):.3e})")

        # I: loss == sum of per-component variances (ddof=0); the code sums over d'
        var_sum = Z.var(axis=0, ddof=0).sum()
        check("I", f"d'={ld} |loss - sum var_ddof0|", abs(loss_code - var_sum), 1e-10)
        print(f"    loss {loss_code:.6e} | sum var {var_sum:.6e} | sum var / d' {var_sum / ld:.6e}")

        # J: grad in theta, (ii) c_t inside the loss (the code) vs (i) c_t detached
        g_ii = val(qml.grad(lambda v: T.svdd_loss_batch_center(v, Xb, ld, qnode))(p))
        c_det = pnp.array(c_t, requires_grad=False)
        g_i = val(qml.grad(lambda v: T.svdd_loss_with_center(v, Xb, ld, qnode, c_det))(p))
        g_i_ps = val(qml.grad(lambda v: pnp.mean(pnp.sum(
            (phi_per_sample(qnode, Xb, v, ld, diff=True) - c_det) ** 2, axis=1)))(p))
        rel = np.linalg.norm(g_ii - g_i) / np.linalg.norm(g_ii)
        rel_ps = np.linalg.norm(g_ii - g_i_ps) / np.linalg.norm(g_ii)
        check("J", f"d'={ld} rel|grad(ii) - grad(i)|", rel, 1e-8)
        check("J", f"d'={ld} rel|grad(ii) - grad(i, per-sample P1)|", rel_ps, 1e-8)
        # power of the test: a centre from ANOTHER batch must give a different gradient
        c_other = pnp.array(phi_per_sample(qnode, other, val(p), ld).mean(axis=0),
                            requires_grad=False)
        g_wrong = val(qml.grad(lambda v: T.svdd_loss_with_center(v, Xb, ld, qnode, c_other))(p))
        rel_wrong = np.linalg.norm(g_ii - g_wrong) / np.linalg.norm(g_ii)
        print(f"    (control: centre of another batch -> rel diff {rel_wrong:.3e}; "
              f"||grad|| {np.linalg.norm(g_ii):.3e})")
        rows.append(dict(latent_dim=ld, loss=loss_code, sum_var=var_sum,
                         grad_c_auto=float(np.linalg.norm(g_auto)),
                         grad_c_fd=float(np.linalg.norm(g_fd)), rel_grad=rel,
                         rel_grad_per_sample=rel_ps, rel_grad_other_batch_centre=rel_wrong))
    return rows


def checks_K_L(qnode, Xs, steps, ld=9, seed=SEED):
    print(f"\n== K, B, D, J over steps, L: train_qsvdd(batch_center=True), {steps} steps, "
          f"d'={ld}, {len(Xs)} images, b={B} ==")
    calls = []
    orig_loss, orig_pnp = T.svdd_loss_batch_center, T.pnp
    proxy = PnpProxy()

    def spy(v, X_batch, latent_dim, qn):
        proxy.tag = len(calls)
        calls.append(dict(theta=val(v).copy(), X=np.array(X_batch)))
        out = orig_loss(v, X_batch, latent_dim, qn)
        proxy.tag = None
        return out

    T.svdd_loss_batch_center, T.pnp = spy, proxy
    rec = {}
    try:
        params, loss_hist, center, _ = T.train_qsvdd(
            Xs, ld, qnode=qnode, steps=steps, batch_size=B, seed=seed, verbose_every=0,
            batch_center=True, record=rec)
    finally:
        T.svdd_loss_batch_center, T.pnp = orig_loss, orig_pnp
    check("K", f"loss calls == steps ({len(calls)} vs {steps})", 0, 0, passed=len(calls) == steps)
    cts = {c["tag"]: c["value"] for c in proxy.calls if isinstance(c["tag"], int)}

    # independent replay: same RandomState sequence, own Adam, c_t detached, P1 per sample
    rng = np.random.RandomState(seed)
    theta = pnp.array(rng.standard_normal(C.N_PARAMS), requires_grad=True)
    opt = qml.AdamOptimizer(stepsize=C.LEARNING_RATE)
    table, thetas = [], [val(theta).copy()]
    for t in range(steps):
        idx = rng.randint(0, len(Xs), size=B)
        Xb = Xs[idx]
        Z = phi_per_sample(qnode, Xb, val(theta), ld)
        c_ref = Z.mean(axis=0)
        c_det = pnp.array(c_ref, requires_grad=False)
        theta_before = val(theta).copy()
        theta, loss_ref = opt.step_and_cost(lambda v: pnp.mean(pnp.sum(
            (phi_per_sample(qnode, Xb, v, ld, diff=True) - c_det) ** 2, axis=1)), theta)
        thetas.append(val(theta).copy())
        check("B", f"step {t}: batch used == X[randint replay]",
              np.max(np.abs(calls[t]["X"] - Xb)), 0.0)
        check("D", f"step {t}: theta seen by the loss == theta_t (replay)",
              np.max(np.abs(calls[t]["theta"] - theta_before)), 1e-12)
        check("D", f"step {t}: theta seen by the loss != theta_(t+1)", 0, 0,
              passed=np.max(np.abs(calls[t]["theta"] - thetas[-1])) > 1e-6)
        check("G", f"step {t}: c_t (code) == mean_axis0 P1(batch, theta_t)",
              np.max(np.abs(cts[t] - c_ref)), 1e-10)
        check("K", f"step {t}: loss_history == replay loss",
              abs(loss_hist[t] - float(val(loss_ref))), 1e-10)
        table.append(dict(step=t, loss=loss_hist[t], c_norm=float(np.linalg.norm(cts[t])),
                          batch_total_var=float(Z.var(axis=0, ddof=0).sum())))
    check("J", "final params: train_qsvdd vs independent detached-centre replay (rel)",
          np.linalg.norm(val(params) - thetas[-1]) / np.linalg.norm(thetas[-1]), 1e-8)
    dc = [np.linalg.norm(cts[t + 1] - cts[t]) for t in range(steps - 1)]
    check("K", "c_t changes between steps: min ||c_(t+1) - c_t||", min(dc), 0, passed=min(dc) > 1e-8)
    print("\n    step | loss         | ||c_t||   | batch total var (ddof=0)")
    for r in table:
        print(f"    {r['step']:4d} | {r['loss']:.6e} | {r['c_norm']:.6f} | {r['batch_total_var']:.6e}")

    # L: c_final (P7) over the whole (small) training set under the final params
    Zall = phi_per_sample(qnode, Xs, val(params), ld)
    check("L", "c_final (train_qsvdd) == mean_axis0 P1(X_train, theta_T)",
          np.max(np.abs(val(center) - Zall.mean(axis=0))), 1e-10)
    check("L", "params returned == record _params_final (no val -> no early stop)",
          np.max(np.abs(val(params) - val(rec["_params_final"]))), 0.0)
    check("L", "record _center_final == returned centre",
          np.max(np.abs(val(rec["_center_final"]) - val(center))), 0.0)
    return table, dict(c_final=val(center).tolist(), steps_dc=[float(x) for x in dc])


def checks_E_F(exp_cls, qubits, data, qnode, rng, steps=3):
    print(f"\n== E, F (and L end to end): Experiments.run_and_log in a temporary runs_dir, "
          f"{steps} steps, every d' ==")
    tr = data.X_train[rng.choice(len(data.X_train), N_SMALL, replace=False)]

    def pick(X, y, k):
        i0 = rng.choice(np.where(y == 0)[0], k, replace=False)
        i1 = rng.choice(np.where(y == 1)[0], k, replace=False)
        i = np.concatenate([i0, i1])
        return X[i], y[i]

    Xv, yv = pick(data.X_val, data.y_val, 16)
    Xt, yt = pick(data.X_test, data.y_test, 16)
    small = OCCData(tr, Xv, yv, Xt, yt, normal_label=data.normal_label,
                    X_train_all=tr, y_train_all=np.full(len(tr), data.normal_label))
    rows = []
    with tempfile.TemporaryDirectory(prefix="verify_cb_") as tmp:
        assert Path(tmp).resolve() != RUNS_DIR.resolve()
        kw = dict(n_qubits=qubits, prefix="verify-cb-", batch_center=True)
        exp = exp_cls(small, runs_dir=tmp, **kw)
        for ld in LATENT_DIMS:
            run, out = exp.run_and_log("verify", small.X_train, latent_dim=ld, seed=SEED,
                                       steps=steps, batch_size=B, verbose_every=0)
            d = Path(run.dir)
            c_fin = np.load(d / "center_final.npy")
            p_fin = np.load(d / "params_final.npy")
            s_fin = np.load(d / "scores_test_final.npy")
            c_sel = np.load(d / "center.npy")
            p_sel = np.load(d / "params.npy")
            Ztr = phi_per_sample(qnode, small.X_train, p_fin, ld)
            Zte = phi_per_sample(qnode, Xt, p_fin, ld)
            s_ref = ((Zte - Ztr.mean(axis=0)) ** 2).sum(axis=1)
            s_nosub = (Zte ** 2).sum(axis=1)
            check("E", f"d'={ld} saved c_final == mean P1(X_train, theta_T)",
                  np.max(np.abs(c_fin - Ztr.mean(axis=0))), 1e-10)
            check("E", f"d'={ld} c_final shape {c_fin.shape}", 0, 0, passed=c_fin.shape == (ld,))
            for cls in (0, 1):
                m = yt == cls
                check("E", f"d'={ld} scores_test_final, class y={cls} ({m.sum()} rows) == "
                           f"sum (P1 - c_final)^2", np.max(np.abs(s_fin[m] - s_ref[m])), 1e-10)
            check("F", f"d'={ld} score without subtraction differs (max|diff|)",
                  np.max(np.abs(s_fin - s_nosub)), 0, passed=np.max(np.abs(s_fin - s_nosub)) > 1e-6)
            Zsel = phi_per_sample(qnode, small.X_train, p_sel, ld)
            check("E", f"d'={ld} diagnostic center.npy == c* of the selected params.npy",
                  np.max(np.abs(c_sel - Zsel.mean(axis=0))), 1e-10)
            auc_ref = float(roc_auc_score(yt, s_ref))
            check("E", f"d'={ld} m.test_auc_final == AUC(recomputed)",
                  abs(out["test_auc_final"] - auc_ref), 1e-12)
            rows.append(dict(latent_dim=ld, best_step=out.get("best_step"),
                             test_auc_final=out["test_auc_final"], center_final_norm=float(
                                 np.linalg.norm(c_fin)), max_score_nosub_diff=float(
                                 np.max(np.abs(s_fin - s_nosub)))))
        written = sorted(p.name for p in Path(tmp).iterdir())
        print(f"    temporary registry {tmp}: {len(written)} entries (index.csv there: "
              f"{'index.csv' in written}); deleted on exit")
    return rows


# ----------------------------------------------------------------------------------------
def collapse_M():
    print("\n== M: collapse (read-only: run folders by glob, never index.csv) ==")

    def runs(pattern):
        out = {}
        for d in sorted(glob.glob(str(RUNS_DIR / pattern))):
            try:
                r = json.load(open(Path(d) / "run.json"))
            except (OSError, ValueError):
                continue
            if r.get("status") != "finished":
                continue
            out[(r["name"], r["config"].get("seed"))] = (Path(d), r)   # latest wins (sorted)
        return out

    def summary(d, r):
        r["metrics"] = {k: (np.nan if v is None else v) for k, v in r["metrics"].items()}
        for k in ("latent_trace_cov", "best_step", "test_auc_init", "test_auc_final"):
            r["metrics"].setdefault(k, np.nan)
        h = np.genfromtxt(d / "history.csv", delimiter=",", names=True)
        loss = np.atleast_1d(h["loss"])
        loss = loss[np.isfinite(loss)]   # the last row (step == steps) holds only val_auc
        m = r["metrics"]
        if not (d / "scores_test_final.npy").exists():
            print(f"    {d.name}: no scores_test_final.npy (run predates it); scores skipped")
            return dict(run_dir=d.name, loss_ratio=float(loss[-10:].mean() / loss[:10].mean()),
                        trace_cov_test=m.get("latent_trace_cov"), best_step=m.get("best_step"),
                        test_auc_init=m.get("test_auc_init"),
                        test_auc_final=m.get("test_auc_final"), anom_over_target=np.nan,
                        score_target_mean=np.nan, score_anom_mean=np.nan,
                        loss_first10=float(loss[:10].mean()), loss_last10=float(loss[-10:].mean()))
        s = np.load(d / "scores_test_final.npy")
        y = np.load(d / "scores_test.npz")["y_true"]
        return dict(run_dir=d.name,loss_first10=float(loss[:10].mean()), loss_last10=float(loss[-10:].mean()),
                    loss_ratio=float(loss[-10:].mean() / loss[:10].mean()),
                    trace_cov_test=m.get("latent_trace_cov"), best_step=m.get("best_step"),
                    test_auc_init=m.get("test_auc_init"), test_auc_final=m.get("test_auc_final"),
                    score_target_mean=float(s[y == 0].mean()),
                    score_anom_mean=float(s[y == 1].mean()),
                    score_target_median=float(np.median(s[y == 0])),
                    score_anom_median=float(np.median(s[y == 1])),
                    anom_over_target=float(s[y == 1].mean() / s[y == 0].mean()))

    out = {}
    for label, prefix in [("cb 8q", "cb-"), ("ref 8q", ""), ("cb 6q", "6q-cb-"), ("ref 6q", "6q-")]:
        names = {prefix + "q1-baseline", prefix + "q1-multiseed"}
        rs = {k: v for k, v in runs(f"*_{prefix}q1-*_d9").items() if k[0] in names}
        rows = {f"{n}/s{s}": summary(d, r) for (n, s), (d, r) in rs.items()}
        out[label] = rows
        if not rows:
            print(f"  {label}: no runs found")
            continue
        for k, v in rows.items():
            if "baseline" in k:
                print(f"    {k} -> {v['run_dir']}")
        ms = [v for k, v in rows.items() if "multiseed" in k]
        print(f"  {label}: {len(rows)} runs")
        for k, v in rows.items():
            if "baseline" in k:
                print(f"    {k}: loss {v['loss_first10']:.3e} -> {v['loss_last10']:.3e} "
                      f"(x{v['loss_ratio']:.2f}) | trace_cov(test) {v['trace_cov_test']:.3e} | "
                      f"AUC init {v['test_auc_init']:.4f} final {v['test_auc_final']:.4f} | "
                      f"score target {v['score_target_mean']:.3e} anomaly "
                      f"{v['score_anom_mean']:.3e} (x{v['anom_over_target']:.2f})")
        if ms:
            f = lambda k: np.array([v[k] for v in ms], dtype=float)  # noqa: E731
            print(f"    multiseed ({len(ms)}): loss ratio last/first10 median "
                  f"{np.median(f('loss_ratio')):.2f} [{f('loss_ratio').min():.2f}, "
                  f"{f('loss_ratio').max():.2f}] | trace_cov(test) median "
                  f"{np.median(f('trace_cov_test')):.3e} | anomaly/target score median "
                  f"{np.median(f('anom_over_target')):.2f} | AUC final mean "
                  f"{f('test_auc_final').mean():.4f} (init {f('test_auc_init').mean():.4f}) | "
                  f"best_step != 500 in {int((f('best_step') != C.STEPS).sum())}")
    return out


def main():
    ap = argparse.ArgumentParser("verify the per-batch centre QSVDD")
    ap.add_argument("--qubits", type=int, choices=(8, 6), default=8)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--out", default=None, help="JSON report path")
    args = ap.parse_args()

    from engine.qsvdd.experiments import Experiments

    index = RUNS_DIR / "index.csv"
    sig0 = file_sig(index)
    t0 = time.time()
    print(f"pennylane {qml.__version__} | qubits {args.qubits} | b={B} | seed {SEED}")
    data = load_data(args.qubits)
    data.X_train = np.asarray(data.X_train, dtype=np.float64)
    data.X_val = np.asarray(data.X_val, dtype=np.float64)
    data.X_test = np.asarray(data.X_test, dtype=np.float64)
    qnode = get_qnode(args.qubits)
    rng = np.random.RandomState(SEED)

    gj = checks_G_to_J(qnode, data.X_train, rng)
    Xs = data.X_train[rng.choice(len(data.X_train), N_SMALL, replace=False)]
    k_table, l_info = checks_K_L(qnode, Xs, args.steps)
    ef = checks_E_F(Experiments, args.qubits, data, qnode, rng)
    m = collapse_M() if args.qubits == 8 else None

    sig1 = file_sig(index)
    changed = sig0 != sig1
    print(f"\nresults/runs/index.csv {'CHANGED during the run (not by this script: it never '
          'writes there; another process?)' if changed else 'unchanged'}: {sig0} -> {sig1}")
    n_fail = sum(not r["passed"] for r in RESULTS)
    print(f"\n{len(RESULTS)} checks, {n_fail} failed, {time.time() - t0:.1f}s")
    out = Path(args.out) if args.out else \
        Path(tempfile.gettempdir()) / f"verify_batch_center_{args.qubits}q.json"
    out.write_text(json.dumps(dict(qubits=args.qubits, checks=RESULTS, G_to_J=gj, K=k_table,
                                   L=l_info, E_F=ef, M=m, index_csv_before=sig0,
                                   index_csv_after=sig1), indent=2, default=float))
    print(f"report: {out}")
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
