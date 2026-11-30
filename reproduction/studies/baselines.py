"""Fixed-design AT, AMS and deterministic completion in the shared CV protocol."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from whichlabels import _active as active
from whichlabels._fit import fit as baseline_fit


class Evaluation(active.FoldEvaluation):
    """The common exact-CV evaluator with a specified attribute acquisition score."""
    def __init__(self, a, b, oracle, tr, te, lam, bounds, idx, delta, cfg, rng):
        self.oracle, self.idx, self.rng, self.cfg = oracle, idx, rng, cfg
        self.n = self.iterations = 0
        r = oracle.r
        training = oracle.query_objects(tr, "cv_training")
        logits = []
        for design in (a, b):
            theta, fit = baseline_fit(design[tr], training, lam)
            self.iterations += fit["iterations"]
            logits.append(np.einsum("ird,d->ir", design[te], theta).ravel())
        va, vb = logits
        la, lb = np.logaddexp(0, va), np.logaddexp(0, vb)
        d0, d1 = la - lb, la - lb - va + vb
        self.constant = float(np.mean(la - lb - .5 * (va - vb)))
        self.coefficient = -(va - vb) / (2 * len(va))
        self.keys = (te[:, None] * r + np.arange(r)).ravel()
        self.lo = self.bound_lo = float(bounds["lower"][idx])
        self.hi = self.bound_hi = float(bounds["upper"][idx])
        known = oracle.seen[self.keys]
        self.unknown = np.flatnonzero(~known & (self.coefficient != 0))
        attr_probability = (training.sum(axis=0) + .5) / (len(tr) + 1)
        self.pred = np.tile(2 * attr_probability - 1, len(te))[self.unknown]
        coef = self.coefficient[self.unknown]
        self.base = self.constant + float(coef @ self.pred)
        if known.any():
            cached = oracle.query_keys(self.keys[known], "evaluation")
            self.base += float(self.coefficient[known] @ (2 * cached - 1))
        if len(self.unknown):
            surrogate = (expit(va) + expit(vb)) / 2
            if cfg["acquisition"] == "AT":
                # Two-candidate average of Kossen et al.'s surrogate expected losses.
                score = (la + lb - surrogate * (va + vb)) / 2
            elif cfg["acquisition"] == "AMS":
                # Hara et al. equation (8), evaluated for both possible binary labels.
                score = (1 - surrogate) * abs(d0) + surrogate * abs(d1)
            else:
                raise ValueError(cfg["acquisition"])
            score = score[self.unknown]
            mass = abs(coef)
            self.q = .9 * score / score.sum() + .1 * mass / mass.sum()
            assert self.q.min() > 0 and np.isclose(self.q.sum(), 1)
            self.cdf = np.cumsum(self.q)
            self.cdf[-1] = 1
            low = coef / self.q * (-1 - self.pred)
            high = coef / self.q * (1 - self.pred)
            self.cs = active.InnerCS(min(low.min(), high.min()), max(low.max(), high.max()),
                                     delta, cfg["inner_lambdas"])
        else:
            self.cs = None
            self.q = self.cdf = np.empty(0)
        self.refresh()


def keys(objects, r):
    return (objects[:, None] * r + np.arange(r)).ravel()


def decide(lower, upper, tol):
    return "A" if upper <= tol else "B" if lower >= -tol else None


def run_path(a, b, oracle, train, test, final, order, penalty, tol, bounds):
    n_folds = len(train)
    r = a.shape[1]
    known_signs = np.zeros(len(a) * r)
    coeff = np.zeros_like(known_signs)
    constant = num_error = 0.
    remaining_l = np.asarray(bounds["lower"])[order]
    remaining_u = np.asarray(bounds["upper"])[order]
    guard = 1e-12

    def interval(n_open):
        center = constant + coeff @ known_signs
        radius = abs(coeff[~oracle.seen]).sum() + num_error
        lower = (center - radius + remaining_l[n_open:].sum()) / n_folds - guard
        upper = (center + radius + remaining_u[n_open:].sum()) / n_folds + guard
        return lower, upper

    opened = 0
    lo, hi = interval(opened)
    choice = decide(lo, hi, tol)
    for fold in order:
        if choice:
            break
        tr, te = train[fold], test[fold]
        y = oracle.query_objects(tr, "training")
        known_signs[keys(tr, r)] = (2*y-1).ravel()
        logits = []
        for z in (a, b):
            theta, info = baseline_fit(z[tr], y, penalty)
            logits.append((z[te] @ theta).ravel())
            num_error += info["residual"] / penalty
        va, vb = logits
        diff = va - vb
        constant += (np.logaddexp(0, va) - np.logaddexp(0, vb) - .5*diff).mean()
        coeff[keys(te, r)] -= .5 * diff / diff.size
        opened += 1
        lo, hi = interval(opened)
        choice = decide(lo, hi, tol)

    evaluation_count = 0
    if choice is None:
        assert opened == n_folds
        unknown = np.flatnonzero(~oracle.seen & (coeff != 0))
        ordered = unknown[np.argsort(-abs(coeff[unknown]), kind="stable")]
        center = float(constant + coeff @ known_signs)
        radius = float(np.sum(abs(coeff[ordered])))
        for key in ordered:
            response = oracle.query_keys(np.array([key]), "evaluation")[0]
            known_signs[key] = 2 * response - 1
            center += coeff[key] * known_signs[key]
            radius = max(0., radius - abs(coeff[key]))
            evaluation_count += 1
            lo = (center - radius - num_error) / n_folds - guard
            hi = (center + radius + num_error) / n_folds + guard
            choice = decide(lo, hi, tol)
            if choice:
                break
        rebuilt = interval(opened)
        assert np.max(abs(np.array(rebuilt) - [lo, hi])) < 5e-13
    assert choice in ("A", "B")
    paid = oracle.query_objects(final, "final")
    z = a if choice == "A" else b
    baseline_fit(z[final], paid, penalty)
    assert sum(oracle.stage_counts.values()) == oracle.count
    assert evaluation_count == oracle.stage_counts.get("evaluation", 0)
    return dict(choice=choice, lower=lo, upper=hi, opened=opened,
                training=oracle.stage_counts.get("training", 0),
                evaluation=evaluation_count, final=oracle.stage_counts["final"],
                total=oracle.count, solver_margin_opened=num_error / n_folds)


def independent_target(a, b, y, train, test, penalty):
    """Independent BFGS objective and test-loss evaluation, outside acquisition."""
    differences = []
    for tr, te in zip(train, test):
        loss = []
        for z in (a, b):
            x = z[tr].reshape(-1, z.shape[-1])
            label = y[tr].ravel()
            def objective(theta):
                v = x @ theta
                value = np.mean(np.logaddexp(0, v) - label*v) + penalty*(theta@theta)/2
                grad = x.T @ (expit(v)-label)/len(v) + penalty*theta
                return value, grad
            res = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS",
                           options=dict(gtol=1e-11, maxiter=250))
            assert np.linalg.norm(res.jac) < 2e-8
            v = z[te] @ res.x
            loss.append(np.mean(np.logaddexp(0, -(2*y[te]-1)*v)))
        differences.append(loss[0] - loss[1])
    return float(np.mean(differences))
